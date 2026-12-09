/*
    This file is part of darktable,
    Copyright (C) 2026 darktable developers.

    darktable is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    darktable is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with darktable.  If not, see <http://www.gnu.org/licenses/>.
*/

// Slang ports of kernels in ../extended.cl

import colorspace;
import color_conversion;

float4 opacity_masks(float x, float shadows_weight, float highlights_weight,
                     float midtones_weight, float mask_grey_fulcrum)
{
  float4 res;
  const float x_offset = (x - mask_grey_fulcrum);
  const float x_offset_norm = fp32_div(x_offset, mask_grey_fulcrum);
  const float alpha = dt_recip(1.f + dtcl_exp(x_offset_norm * shadows_weight));    // opacity of shadows
  const float beta = dt_recip(1.f + dtcl_exp(-x_offset_norm * highlights_weight)); // opacity of highlights
  const float gamma = dtcl_exp(-fsquare(x_offset) * midtones_weight / 4.f) * fsquare(1.f - alpha)
                      * fsquare(1.f - beta) * 8.f; // opacity of midtones

  res.x = alpha;
  res.y = gamma;
  res.z = beta;
  res.w = 0.f;
  return res;
}

// dt_iop_colorbalancrgb_saturation_t
static const int DT_COLORBALANCE_SATURATION_JZAZBZ = 0;

[shader("compute")]
[numthreads(16, 16, 1)]
void colorbalancergb(uint3 gid : SV_DispatchThreadID,
                     uniform ImageIn in, uniform ImageOut out,
                     uniform int width, uniform int height,
                     uniform StructuredBuffer<ProfileInfo> profile_info,
                     uniform StructuredBuffer<float> matrix_in, uniform StructuredBuffer<float> matrix_out,
                     uniform StructuredBuffer<float> gamut_lut,
                     uniform float shadows_weight, uniform float highlights_weight, uniform float midtones_weight,
                     uniform float mask_grey_fulcrum,
                     uniform float hue_angle, uniform float chroma_global, uniform float chroma[4], uniform float vibrance,
                     uniform float global_offset[4], uniform float shadows[4], uniform float highlights[4],
                     uniform float midtones[4],
                     uniform float white_fulcrum, uniform float midtones_Y,
                     uniform float grey_fulcrum, uniform float contrast,
                     uniform float brilliance_global, uniform float brilliance[4],
                     uniform float saturation_global, uniform float saturation[4],
                     uniform int mask_display, uniform int mask_type, uniform int checker_1, uniform int checker_2,
                     uniform float checker_color_1[4], uniform float checker_color_2[4], uniform float L_white,
                     uniform int saturation_formula,
                     uniform StructuredBuffer<float> hue_rotation_matrix)
{
  // float4 arguments are passed as float[4]: a float4 aligns to 16 bytes and
  // the padding pushes the parameters past 256 bytes of push constants
  const float4 chroma4 = float4(chroma[0], chroma[1], chroma[2], chroma[3]);
  const float4 global_offset4 = float4(global_offset[0], global_offset[1], global_offset[2], global_offset[3]);
  const float4 shadows4 = float4(shadows[0], shadows[1], shadows[2], shadows[3]);
  const float4 highlights4 = float4(highlights[0], highlights[1], highlights[2], highlights[3]);
  const float4 midtones4 = float4(midtones[0], midtones[1], midtones[2], midtones[3]);
  const float4 brilliance4 = float4(brilliance[0], brilliance[1], brilliance[2], brilliance[3]);
  const float4 saturation4 = float4(saturation[0], saturation[1], saturation[2], saturation[3]);
  const float4 checker_rgba_1 = float4(checker_color_1[0], checker_color_1[1], checker_color_1[2], checker_color_1[3]);
  const float4 checker_rgba_2 = float4(checker_color_2[0], checker_color_2[1], checker_color_2[2], checker_color_2[3]);
  const int x = gid.x;
  const int y = gid.y;
  // the kernel doesn't use the profile or the hue angle, but Metal drops
  // parameters nothing reads
  if(width < 0) out.write(int2(0), float4(profile_info[0].grey, hue_angle, 0.f, 0.f));
  if(x >= width || y >= height) return;
  // we clip pipeline RGB while reading; this also ensures a proper alpha
  const float4 pix_in = max(float4(0.0f), in.Areadpixel(x, y));

  float4 XYZ_D65 = float4(0.f);
  float4 LMS = float4(0.f);
  float4 RGB = float4(0.f);
  float4 Yrg = float4(0.f);
  float4 Ych = float4(0.f);

  RGB = pix_in;

  // go to CIE 2006 LMS D65
  LMS = matrix_product_float4(RGB, matrix_in);

  // go to Filmlight Yrg
  Yrg = LMS_to_Yrg(LMS);

  // go to Ych
  Ych = Yrg_to_Ych(Yrg);

  // sanitize input: no negative luminance
  Ych.x = max(Ych.x, 0.f);
  const float4 opacities = opacity_masks(dtcl_pow(Ych.x, 0.4101205819200422f), // center middle grey in 50 %
                                         shadows_weight, highlights_weight, midtones_weight, mask_grey_fulcrum);
  const float4 opacities_comp = float4(1.f) - opacities;

  // hue shift, now because we need the gamut limit at output hue right
  // after. The hue rotation is a matrix multiplication.
  const float cos_h = Ych.z;
  const float sin_h = Ych.w;
  Ych.z = fma(hue_rotation_matrix[0], cos_h, hue_rotation_matrix[1] * sin_h);
  Ych.w = fma(hue_rotation_matrix[2], cos_h, hue_rotation_matrix[3] * sin_h);

  // linear chroma: distance to achromatic at constant luminance in scene-referred
  const float chroma_boost = chroma_global + dot(opacities, chroma4);
  const float vib = vibrance * (1.0f - dtcl_pow(Ych.y, abs(vibrance)));
  const float chroma_factor = max(1.f + chroma_boost + vib, 0.f);
  Ych.y *= chroma_factor;

  // clip chroma at constant Y and hue
  Ych = gamut_check_Yrg(Ych);

  // go to Yrg for real
  Yrg = Ych_to_Yrg(Ych);

  // go to LMS
  LMS = Yrg_to_LMS(Yrg);

  // go to Filmlight RGB
  RGB = LMS_to_gradingRGB(LMS);

  // color balance

  // global: offset
  RGB += global_offset4;

  // highlights, shadows: 2 slopes with masking
  RGB *= opacities_comp.z * (opacities_comp.x + opacities.x * shadows4) + opacities.z * highlights4;

  // midtones: power with sign preservation
  RGB = sign(RGB) * dtcl_pow(abs(RGB) / white_fulcrum, midtones4) * white_fulcrum;

  // for the non-linear ops we need to go in Yrg again because RGB doesn't preserve color
  LMS = gradingRGB_to_LMS(RGB);
  Yrg = LMS_to_Yrg(LMS);

  // Y midtones power (gamma)
  Yrg.x = dtcl_pow(max(Yrg.x / white_fulcrum, 0.f), midtones_Y) * white_fulcrum;

  // Y fulcrumed contrast
  Yrg.x = grey_fulcrum * dtcl_pow(Yrg.x / grey_fulcrum, contrast);

  LMS = Yrg_to_LMS(Yrg);
  XYZ_D65 = LMS_to_XYZ(LMS);

  // perceptual color adjustments
  if(saturation_formula == DT_COLORBALANCE_SATURATION_JZAZBZ)
  {
    // go to JzAzBz for perceptual saturation
    float4 Jab = XYZ_to_JzAzBz(XYZ_D65);

    // convert to JCh
    float JC[2] = { Jab.x, dt_fast_hypot(Jab.y, Jab.z) }; // brightness/chroma vector
    const float h = dt_atan2(Jab.z, Jab.y);              // hue: (a, b) angle

    // project JC onto S, the saturation eigenvector, with orthogonal vector O
    const float T = dt_atan2(JC[1], JC[0]); // angle of the eigenvector over the hue plane
    const float sin_T = dtcl_sin(T);
    const float cos_T = dtcl_cos(T);
    const float M_rot_dir[2][2] = { { cos_T, sin_T },
                                    { -sin_T, cos_T } };
    const float M_rot_inv[2][2] = { { cos_T, -sin_T },
                                    { sin_T, cos_T } };
    float SO[2];

    // brilliance & saturation: mix of chroma and luminance
    const float boosts[2] = { 1.f + brilliance_global + dot(opacities, brilliance4), // move in S direction
                              saturation_global + dot(opacities, saturation4) };     // move in O direction

    SO[0] = JC[0] * M_rot_dir[0][0] + JC[1] * M_rot_dir[0][1];
    SO[1] = SO[0] * clamp(T * boosts[1], -T, M_PI_F / 2.f - T);
    SO[0] = max(SO[0] * boosts[0], 0.f);

    // project back to JCh, that is rotate back of -T angle
    JC[0] = max(SO[0] * M_rot_inv[0][0] + SO[1] * M_rot_inv[0][1], 0.f);
    JC[1] = max(SO[0] * M_rot_inv[1][0] + SO[1] * M_rot_inv[1][1], 0.f);

    // gamut mapping
    const float out_max_sat_h = lookup_gamut(gamut_lut, h);
    // if JC[0] == 0, the saturation / luminance ratio is infinite: assign the largest practical value we have
    const float sat = (JC[0] > 0.f) ? soft_clip(JC[1] / JC[0], 0.8f * out_max_sat_h, out_max_sat_h)
                                    : out_max_sat_h;
    const float max_C_at_sat = JC[0] * sat;
    // if sat == 0, the chroma is zero: assign the original luminance because there's no need to gamut map
    const float max_J_at_sat = (sat > 0.f) ? JC[1] / sat : JC[0];
    JC[0] = (JC[0] + max_J_at_sat) / 2.f;
    JC[1] = (JC[1] + max_C_at_sat) / 2.f;

    // gamut-clip in Jch at constant hue and lightness, e.g. find the max
    // chroma available at current hue that doesn't yield negative L'M'S'
    // values, which will need to be clipped during conversion
    const float cos_H = dtcl_cos(h);
    const float sin_H = dtcl_sin(h);

    const float d0 = 1.6295499532821566e-11f;
    const float d = -0.56f;
    float Iz = JC[0] + d0;
    Iz /= (1.f + d - d * Iz);
    Iz = max(Iz, 0.f);

    const float4 AI[3] = { float4(1.0f, 0.1386050432715393f, 0.0580473161561189f, 0.0f),
                           float4(1.0f, -0.1386050432715393f, -0.0580473161561189f, 0.0f),
                           float4(1.0f, -0.0960192420263190f, -0.8118918960560390f, 0.0f) };

    // do a test conversion to L'M'S'
    const float4 IzAzBz = float4(Iz, JC[1] * cos_H, JC[1] * sin_H, 0.f);
    LMS.x = dot(AI[0], IzAzBz);
    LMS.y = dot(AI[1], IzAzBz);
    LMS.z = dot(AI[2], IzAzBz);

    // clip chroma
    float max_C = JC[1];
    if(LMS.x < 0.f)
      max_C = min(-Iz / (AI[0].y * cos_H + AI[0].z * sin_H), max_C);

    if(LMS.y < 0.f)
      max_C = min(-Iz / (AI[1].y * cos_H + AI[1].z * sin_H), max_C);

    if(LMS.z < 0.f)
      max_C = min(-Iz / (AI[2].y * cos_H + AI[2].z * sin_H), max_C);

    // project back to JzAzBz for real
    Jab.x = JC[0];
    Jab.y = max_C * cos_H;
    Jab.z = max_C * sin_H;

    XYZ_D65 = JzAzBz_2_XYZ(Jab);
  }
  else
  {
    float4 xyY = dt_D65_XYZ_to_xyY(XYZ_D65);
    float4 JCH = xyY_to_dt_UCS_JCH(xyY, L_white);
    float4 HCB = dt_UCS_JCH_to_HCB(JCH);

    const float radius = dt_fast_hypot(HCB.y, HCB.z);
    const float sin_T = (radius > 0.f) ? HCB.y / radius : 0.f;
    const float cos_T = (radius > 0.f) ? HCB.z / radius : 0.f;
    const float M_rot_inv[2][2] = { { cos_T, sin_T }, { -sin_T, cos_T } };

    const float P = max(1.175494350822287507969e-38f, HCB.y);
    const float W = sin_T * HCB.y + cos_T * HCB.z;

    float a = max(1.f + saturation_global + dot(opacities, saturation4), 0.f);
    const float b = max(1.f + brilliance_global + dot(opacities, brilliance4), 0.f);

    const float max_a = fp32_div(dt_fast_hypot(P, W), P);
    a = soft_clip(a, 0.5f * max_a, max_a);

    const float P_prime = (a - 1.f) * P;
    const float W_prime = dt_sqrt_refined(fsquare(P) * (1.f - fsquare(a)) + fsquare(W)) * b;

    HCB.y = max(M_rot_inv[0][0] * P_prime + M_rot_inv[0][1] * W_prime, 0.f);
    HCB.z = max(M_rot_inv[1][0] * P_prime + M_rot_inv[1][1] * W_prime, 0.f);

    JCH = dt_UCS_HCB_to_JCH(HCB);

    // gamut mapping
    const float max_colorfulness = lookup_gamut(gamut_lut, JCH.z); // WARNING: this is M²
    const float max_chroma = fp32_div((15.932993652962535f * dtcl_pow(JCH.x * L_white, 0.6523997524738018f))
                                      * dtcl_pow(max_colorfulness, 0.6007557017508491f), L_white);
    const float4 JCH_gamut_boundary = float4(JCH.x, max_chroma, JCH.z, 0.f);
    const float4 HSB_gamut_boundary = dt_UCS_JCH_to_HSB(JCH_gamut_boundary);

    // clip saturation at constant brightness
    float4 HSB = float4(HCB.x, (HCB.z > 0.f) ? HCB.y / HCB.z : 0.f, HCB.z, 0.f);
    HSB.y = soft_clip(HSB.y, 0.8f * HSB_gamut_boundary.y, HSB_gamut_boundary.y);

    JCH = dt_UCS_HSB_to_JCH(HSB);
    xyY = dt_UCS_JCH_to_xyY(JCH, L_white);
    XYZ_D65 = dt_xyY_to_XYZ(xyY);
  }

  // project back to D50 pipeline RGB
  RGB = matrix_product_float4(XYZ_D65, matrix_out);

  if(mask_display != 0)
  {
    // draw checkerboard
    float4 color;
    if(x % checker_1 < x % checker_2)
    {
      if(y % checker_1 < y % checker_2) color = checker_rgba_2;
      else color = checker_rgba_1;
    }
    else
    {
      if(y % checker_1 < y % checker_2) color = checker_rgba_1;
      else color = checker_rgba_2;
    }
    const float opacity = opacities[mask_type];
    const float opacity_comp = 1.0f - opacity;

    RGB = opacity_comp * color + opacity * max(RGB, float4(0.f));
    RGB.w = 1.0f; // alpha is opaque, we need to preview it
  }
  else
  {
    RGB = max(RGB, float4(0.f));
    RGB.w = pix_in.w; // alpha copy
  }

  out.write(int2(x, y), RGB);
}

// TEA encryption as a cheap per pixel random number
void _encrypt_tea(inout uint2 v)
{
  const uint key[4] = { 0xa341316cu, 0xc8013ea4u, 0xad90777du, 0x7e95761eu };
  const uint delta = 0x9e3779b9u;
  uint sum = 0u;
  for(int i = 0; i < 8; i++)
  {
    sum += delta;
    v.x += ((v.y << 4) + key[0]) ^ (v.y + sum) ^ ((v.y >> 5) + key[1]);
    v.y += ((v.x << 4) + key[2]) ^ (v.x + sum) ^ ((v.x >> 5) + key[3]);
  }
}

// triangular probability density function in [-1, 1]
float _tpdf(uint urandom)
{
  const float frandom = float(urandom) / float(0xFFFFFFFFu);
  return frandom < 0.5f ? (sqrt(2.0f * frandom) - 1.0f) : (1.0f - sqrt(2.0f * (1.0f - frandom)));
}

// dither_random in ../extended.cl: random dither with the noise of each
// pixel seeded by its position, as in _process_random()
[shader("compute")]
[numthreads(16, 16, 1)]
void dither_random(uint3 gid : SV_DispatchThreadID,
                   uniform ImageIn in, uniform ImageOut out, uniform int width, uniform int height,
                   uniform float dither)
{
  const int x = gid.x;
  const int y = gid.y;

  if(x >= width || y >= height) return;

  uint2 tea_state = uint2(uint(y * width + x), 0u);
  _encrypt_tea(tea_state);
  const float dith = dither * _tpdf(tea_state.x);

  // CLIP() of the CPU code, which also maps NaN to 0
  const float4 v = in.read(int2(x, y)) + dith;
  out.write(int2(x, y), float4(v.x >= 0.0f ? min(v.x, 1.0f) : 0.0f, v.y >= 0.0f ? min(v.y, 1.0f) : 0.0f,
                               v.z >= 0.0f ? min(v.z, 1.0f) : 0.0f, v.w >= 0.0f ? min(v.w, 1.0f) : 0.0f));
}

/* kernel for the vignette plugin. */
[shader("compute")]
[numthreads(16, 16, 1)]
void vignette(uint3 gid : SV_DispatchThreadID,
              uniform ImageIn in, uniform ImageOut out, uniform int width, uniform int height,
              uniform float2 scale, uniform float2 roi_center_scaled, uniform float2 expt,
              uniform float dscale, uniform float fscale, uniform float brightness, uniform float saturation,
              uniform float dither, uniform int unbound)
{
  const int x = gid.x;
  const int y = gid.y;

  if(x >= width || y >= height) return;

  uint2 tea_state = uint2(uint(y * width + x), 0u);
  _encrypt_tea(tea_state);

  const float2 pv = abs(float2(x, y) * scale - roi_center_scaled);

  const float cplen = dtcl_pow(dtcl_pow(pv.x, expt.x) + dtcl_pow(pv.y, expt.x), expt.y);

  float weight = 0.0f;
  float dith = 0.0f;

  if(cplen >= dscale)
  {
    weight = ((cplen - dscale) / fscale);

    dith = (weight <= 1.0f && weight >= 0.0f) ? dither * _tpdf(tea_state.x) : 0.0f;

    weight = weight >= 1.0f ? 1.0f : (weight <= 0.0f ? 0.0f : 0.5f - dtcl_cos(M_PI_F * weight) / 2.0f);
  }

  float4 pixel = in.read(int2(x, y));

  if(weight > 0.0f)
  {
    const float falloff = brightness < 0.0f ? 1.0f + (weight * brightness) : weight * brightness;

    pixel.xyz = (brightness < 0.0f ? pixel * falloff + dith : pixel + falloff + dith).xyz;

    pixel.xyz = unbound != 0 ? pixel.xyz : clamp(pixel, float4(0.0f), float4(1.0f)).xyz;

    const float mv = (pixel.x + pixel.y + pixel.z) / 3.0f;
    const float wss = weight * saturation;

    pixel.xyz = (pixel - (mv - pixel) * wss).xyz;

    pixel.xyz = unbound != 0 ? pixel.xyz : clamp(pixel, float4(0.0f), float4(1.0f)).xyz;
  }

  out.write(int2(x, y), pixel);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void colorcontrast(uint3 gid : SV_DispatchThreadID,
                   uniform ImageIn in, uniform ImageOut out, uniform int width, uniform int height,
                   uniform float4 scale, uniform float4 offset, uniform int unbound)
{
  const int x = gid.x;
  const int y = gid.y;
  if(x >= width || y >= height) return;

  float4 pixel = in.Areadpixel(x, y);
  pixel.xyz = (pixel * scale + offset).xyz;
  pixel.y = unbound != 0 ? pixel.y : clamp(pixel.y, -128.0f, 128.0f);
  pixel.z = unbound != 0 ? pixel.z : clamp(pixel.z, -128.0f, 128.0f);
  out.write(int2(x, y), pixel);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void colorize(uint3 gid : SV_DispatchThreadID,
              uniform ImageIn in, uniform ImageOut out, uniform int width, uniform int height,
              uniform float mix, uniform float L, uniform float a, uniform float b)
{
  const int x = gid.x;
  const int y = gid.y;
  if(x >= width || y >= height) return;

  float4 pixel = in.Areadpixel(x, y);
  pixel.x = pixel.x * mix + L - 50.0f * mix;
  pixel.y = a;
  pixel.z = b;
  out.write(int2(x, y), pixel);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void velvia(uint3 gid : SV_DispatchThreadID,
            uniform ImageIn in, uniform ImageOut out, uniform int width, uniform int height,
            uniform float strength, uniform float bias)
{
  const int x = gid.x;
  const int y = gid.y;
  if(x >= width || y >= height) return;

  const float4 pixel = in.Areadpixel(x, y);

  // calculate vibrance, and apply boost velvia saturation at least saturated pixels
  const float pmax = max(pixel.x, max(pixel.y, pixel.z));
  const float pmin = min(pixel.x, min(pixel.y, pixel.z));
  const float plum = (pmax + pmin) / 2.0f;
  const float psat = (plum <= 0.5f) ? (pmax - pmin) / (1e-5f + pmax + pmin)
                                    : (pmax - pmin) / (1e-5f + max(0.0f, 2.0f - pmax - pmin));

  const float pweight = clipf(((1.0f - (1.5f * psat)) + ((1.0f + (abs(plum - 0.5f) * 2.0f)) * (1.0f - bias)))
                              / (1.0f + (1.0f - bias)));
  const float saturation = strength * pweight;

  float4 opixel;
  opixel.x = clipf(pixel.x + saturation * (pixel.x - 0.5f * (pixel.y + pixel.z)));
  opixel.y = clipf(pixel.y + saturation * (pixel.y - 0.5f * (pixel.z + pixel.x)));
  opixel.z = clipf(pixel.z + saturation * (pixel.z - 0.5f * (pixel.x + pixel.y)));
  opixel.w = pixel.w;
  out.write(int2(x, y), opixel);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void vibrance(uint3 gid : SV_DispatchThreadID,
              uniform ImageIn in, uniform ImageOut out, uniform int width, uniform int height,
              uniform float amount)
{
  const int x = gid.x;
  const int y = gid.y;
  if(x >= width || y >= height) return;

  float4 pixel = in.Areadpixel(x, y);
  const float sw = dt_fast_hypot(pixel.y, pixel.z) / 256.0f;
  const float ls = 1.0f - amount * sw * 0.25f;
  const float ss = 1.0f + amount * sw;
  pixel.x *= ls;
  pixel.y *= ss;
  pixel.z *= ss;
  out.write(int2(x, y), pixel);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void splittoning(uint3 gid : SV_DispatchThreadID,
                 uniform ImageIn in, uniform ImageOut out, uniform int width, uniform int height,
                 uniform float compress, uniform float balance, uniform float shadow_hue,
                 uniform float shadow_saturation, uniform float highlight_hue, uniform float highlight_saturation)
{
  const int x = gid.x;
  const int y = gid.y;
  if(x >= width || y >= height) return;

  float4 pixel = in.Areadpixel(x, y);
  float4 hsl = RGB_2_HSL(pixel);

  if(hsl.z < balance - compress || hsl.z > balance + compress)
  {
    const bool shadow = hsl.z < balance;
    const float ra = shadow ? clipf(2.0f * abs(-balance + compress + hsl.z))
                            : clipf(2.0f * abs(-balance - compress + hsl.z));
    hsl.x = shadow ? shadow_hue : highlight_hue;
    hsl.y = shadow ? shadow_saturation : highlight_saturation;

    const float4 mixrgb = HSL_2_RGB(hsl);
    pixel.xyz = clamp(pixel * (1.0f - ra) + mixrgb * ra, float4(0.0f), float4(1.0f)).xyz;
  }
  out.write(int2(x, y), pixel);
}

float GAUSS(float center, float wings, float x)
{
  const float b = -1.0f + center * 2.0f;
  const float c = (wings / 10.0f) / 2.0f;
  return exp(-(x - b) * (x - b) / (c * c));
}

[shader("compute")]
[numthreads(16, 16, 1)]
void relight(uint3 gid : SV_DispatchThreadID,
             uniform ImageIn in, uniform ImageOut out, uniform int width, uniform int height,
             uniform float center, uniform float wings, uniform float ev)
{
  const int x = gid.x;
  const int y = gid.y;
  if(x >= width || y >= height) return;

  float4 pixel = in.Areadpixel(x, y);
  const float lightness = pixel.x / 100.0f;
  const float value = -1.0f + (lightness * 2.0f);
  float gauss = GAUSS(center, wings, value);
  if(isnan(gauss) || isinf(gauss)) gauss = 0.0f;

  float relight = dt_recip(exp2(-ev * clipf(gauss)));
  if(isnan(relight) || isinf(relight)) relight = 1.0f;

  pixel.x = 100.0f * clipf(lightness * relight);
  out.write(int2(x, y), pixel);
}

float fastlog2(float x)
{
  const uint vx = asuint(x);
  const float mx = asfloat((vx & 0x007FFFFFu) | 0x3f000000u);
  const float y = float(vx) * 1.1920928955078125e-7f;
  return y - 124.22551499f - 1.498030302f * mx - 1.72587999f / (0.3520887068f + mx);
}

float thinplate(float4 x, float4 y)
{
  const float r2 = (x.x - y.x) * (x.x - y.x) + (x.y - y.y) * (x.y - y.y) + (x.z - y.z) * (x.z - y.z);
  return r2 * M_LN2f * fastlog2(max(1e-8f, r2));
}

[shader("compute")]
[numthreads(16, 16, 1)]
void colorchecker(uint3 gid : SV_DispatchThreadID,
                  uniform ImageIn in, uniform ImageOut out, uniform int width, uniform int height,
                  uniform int num_patches, uniform StructuredBuffer<float4> params)
{
  const int x = gid.x;
  const int y = gid.y;
  if(x >= width || y >= height) return;

  // params holds the source patches, their coefficients and the 4 polynomial coefficients
  const int coeff = num_patches;
  const int poly = 2 * num_patches;

  const float4 ipixel = in.readpixel(x, y);
  float4 opixel = params[poly] + params[poly + 1] * ipixel.x + params[poly + 2] * ipixel.y
                  + params[poly + 3] * ipixel.z;

  for(int k = 0; k < num_patches; k++)
    opixel += params[coeff + k] * thinplate(ipixel, params[k]);

  opixel.w = ipixel.w;
  out.write(int2(x, y), opixel);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void primaries(uint3 gid : SV_DispatchThreadID,
               uniform ImageIn in, uniform ImageOut out, uniform int width, uniform int height,
               uniform StructuredBuffer<float> matrix)
{
  const int x = gid.x;
  const int y = gid.y;
  if(x >= width || y >= height) return;

  const float4 ipixel = in.Areadpixel(x, y);
  float4 opixel = matrix_product_float4(ipixel, matrix);
  opixel.w = ipixel.w;
  out.write(int2(x, y), opixel);
}

// one kernel for both signs of the density, which the OpenCL code splits in
// graduatedndp and graduatedndm
[shader("compute")]
[numthreads(16, 16, 1)]
void graduatednd(uint3 gid : SV_DispatchThreadID,
                 uniform ImageIn in, uniform ImageOut out, uniform int width, uniform int height,
                 uniform float4 color, uniform float density, uniform float length_base,
                 uniform float length_inc_x, uniform float length_inc_y)
{
  const int x = gid.x;
  const int y = gid.y;
  if(x >= width || y >= height) return;

  float4 pixel = in.Areadpixel(x, y);
  const float len = length_base + y * length_inc_y + x * length_inc_x;
  if(density > 0.0f)
  {
    const float dens = dtcl_exp2(density * clipf(0.5f + len));
    pixel = fp32_div_4(pixel, color + (float4(1.0f) - color) * float4(dens));
  }
  else
  {
    const float dens = dtcl_exp2(-density * clipf(0.5f - len));
    pixel = pixel * (color + (float4(1.0f) - color) * float4(dens));
  }
  out.write(int2(x, y), pixel);
}

// _channelmixer_operation_mode_t
static const int OPERATION_MODE_RGB = 0;
static const int OPERATION_MODE_GRAY = 1;
static const int OPERATION_MODE_HSL_V1 = 2;
static const int OPERATION_MODE_HSL_V2 = 3;

float3 _mix3(float4 p, StructuredBuffer<float> m)
{
  return float3(p.x * m[0] + p.y * m[1] + p.z * m[2],
                p.x * m[3] + p.y * m[4] + p.z * m[5],
                p.x * m[6] + p.y * m[7] + p.z * m[8]);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void channelmixer(uint3 gid : SV_DispatchThreadID,
                  uniform ImageIn in, uniform ImageOut out, uniform int width, uniform int height,
                  uniform int operation_mode, uniform StructuredBuffer<float> hsl_matrix,
                  uniform StructuredBuffer<float> rgb_matrix)
{
  const int x = gid.x;
  const int y = gid.y;
  if(x >= width || y >= height) return;

  float4 pixel = in.Areadpixel(x, y);
  float4 opixel = float4(0.0f, 0.0f, 0.0f, pixel.w);

  if(operation_mode == OPERATION_MODE_RGB)
  {
    opixel.xyz = max(_mix3(pixel, rgb_matrix), float3(0.0f));
  }
  else if(operation_mode == OPERATION_MODE_GRAY)
  {
    const float gray = max(pixel.x * rgb_matrix[0] + pixel.y * rgb_matrix[1] + pixel.z * rgb_matrix[2], 0.0f);
    opixel = float4(gray, gray, gray, pixel.w);
  }
  else if(operation_mode == OPERATION_MODE_HSL_V1)
  {
    const float hmix = clipf(pixel.x * hsl_matrix[0]) + pixel.y * hsl_matrix[1] + pixel.z * hsl_matrix[2];
    const float smix = clipf(pixel.x * hsl_matrix[3]) + pixel.y * hsl_matrix[4] + pixel.z * hsl_matrix[5];
    const float lmix = clipf(pixel.x * hsl_matrix[6]) + pixel.y * hsl_matrix[7] + pixel.z * hsl_matrix[8];
    if(hmix != 0.0f || smix != 0.0f || lmix != 0.0f)
    {
      float4 hsl = RGB_2_HSL(pixel);
      hsl.x = (hmix != 0.0f) ? hmix : hsl.x;
      hsl.y = (smix != 0.0f) ? smix : hsl.y;
      hsl.z = (lmix != 0.0f) ? lmix : hsl.z;
      pixel = HSL_2_RGB(hsl);
    }
    const float3 o = _mix3(pixel, rgb_matrix);
    opixel.xyz = float3(clipf(o.x), clipf(o.y), clipf(o.z));
  }
  else if(operation_mode == OPERATION_MODE_HSL_V2)
  {
    const float3 m = _mix3(pixel, hsl_matrix);
    const float hmix = clipf(m.x);
    const float smix = clipf(m.y);
    const float lmix = clipf(m.z);
    if(hmix != 0.0f || smix != 0.0f || lmix != 0.0f)
    {
      pixel = float4(clipf(pixel.x), clipf(pixel.y), clipf(pixel.z), pixel.w);
      float4 hsl = RGB_2_HSL(pixel);
      hsl.x = (hmix != 0.0f) ? hmix : hsl.x;
      hsl.y = (smix != 0.0f) ? smix : hsl.y;
      hsl.z = (lmix != 0.0f) ? lmix : hsl.z;
      pixel = HSL_2_RGB(hsl);
    }
    opixel.xyz = max(_mix3(pixel, rgb_matrix), float3(0.0f));
  }
  out.write(int2(x, y), opixel);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void colorbalance(uint3 gid : SV_DispatchThreadID,
                  uniform ImageIn in, uniform ImageOut out, uniform int width, uniform int height,
                  uniform float4 lift, uniform float4 gain, uniform float4 gamma_inv)
{
  const int x = gid.x;
  const int y = gid.y;
  if(x >= width || y >= height) return;

  float4 Lab = in.Areadpixel(x, y);
  float4 sRGB = XYZ_to_sRGB(Lab_to_XYZ(Lab));

  // lift gamma gain
  sRGB = select(sRGB <= float4(0.0031308f), 12.92f * sRGB,
                (1.0f + 0.055f) * dtcl_pow(sRGB, float4(1.0f / 2.4f)) - float4(0.055f));
  sRGB = dtcl_pow(max(((sRGB - float4(1.0f)) * lift + float4(1.0f)) * gain, float4(0.0f)), gamma_inv);
  sRGB = select(sRGB <= float4(0.04045f), fp32_div_4(sRGB, float4(12.92f)),
                dtcl_pow(fp32_div_4(sRGB + float4(0.055f), float4(1.0f + 0.055f)), float4(2.4f)));
  Lab.xyz = XYZ_to_Lab(sRGB_to_XYZ(sRGB)).xyz;
  out.write(int2(x, y), Lab);
}

float4 _colorbalance_saturation(float4 RGB, float luma, float saturation)
{
  return float4(luma) + float4(saturation) * (RGB - float4(luma));
}

float4 _colorbalance_finish(float4 RGB, float contrast, float grey, float saturation_out)
{
  // saturation output
  if(saturation_out != 1.0f)
    RGB = _colorbalance_saturation(RGB, prophotorgb_to_XYZ(RGB).y, saturation_out);

  // fulcrum contrast
  if(contrast != 1.0f)
    RGB = select(RGB <= float4(0.0f), float4(0.0f), dtcl_pow(fp32_div_4(RGB, float4(grey)), float4(contrast)) * float4(grey));
  return RGB;
}

[shader("compute")]
[numthreads(16, 16, 1)]
void colorbalance_lgg(uint3 gid : SV_DispatchThreadID,
                      uniform ImageIn in, uniform ImageOut out, uniform int width, uniform int height,
                      uniform float4 lift, uniform float4 gain, uniform float4 gamma_inv,
                      uniform float saturation, uniform float contrast, uniform float grey,
                      uniform float saturation_out)
{
  const int x = gid.x;
  const int y = gid.y;
  if(x >= width || y >= height) return;

  float4 Lab = in.Areadpixel(x, y);
  const float4 XYZ = Lab_to_XYZ(Lab);
  float4 RGB = XYZ_to_prophotorgb(XYZ);

  // saturation input
  if(saturation != 1.0f) RGB = _colorbalance_saturation(RGB, XYZ.y, saturation);

  // lift gamma gain
  RGB = select(RGB <= float4(0.0f), float4(0.0f), dtcl_pow(RGB, float4(1.0f / 2.2f)));
  RGB = ((RGB - float4(1.0f)) * lift + float4(1.0f)) * gain;
  RGB = select(RGB <= float4(0.0f), float4(0.0f), dtcl_pow(RGB, gamma_inv * float4(2.2f)));

  RGB = _colorbalance_finish(RGB, contrast, grey, saturation_out);
  Lab.xyz = prophotorgb_to_Lab(RGB).xyz;
  out.write(int2(x, y), Lab);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void colorbalance_cdl(uint3 gid : SV_DispatchThreadID,
                      uniform ImageIn in, uniform ImageOut out, uniform int width, uniform int height,
                      uniform float4 lift, uniform float4 gain, uniform float4 gamma,
                      uniform float saturation, uniform float contrast, uniform float grey,
                      uniform float saturation_out)
{
  const int x = gid.x;
  const int y = gid.y;
  if(x >= width || y >= height) return;

  float4 Lab = in.Areadpixel(x, y);
  const float4 XYZ = Lab_to_XYZ(Lab);
  float4 RGB = XYZ_to_prophotorgb(XYZ);

  // saturation input
  if(saturation != 1.0f) RGB = _colorbalance_saturation(RGB, XYZ.y, saturation);

  // lift power slope
  RGB = RGB * gain + lift;
  RGB = select(RGB <= float4(0.0f), float4(0.0f), dtcl_pow(RGB, gamma));

  RGB = _colorbalance_finish(RGB, contrast, grey, saturation_out);
  Lab.xyz = prophotorgb_to_Lab(RGB).xyz;
  out.write(int2(x, y), Lab);
}

#define COLORMAPPING_HISTN (1 << 11)
#define COLORMAPPING_MAXN 5

// inverse distance weighting according to D. Shepard's method, with power
// parameter 2.0
void _colormapping_clusters(const float4 col, const int n, StructuredBuffer<float2> mean,
                            inout float weight[COLORMAPPING_MAXN])
{
  float mdist = float.maxValue;
  for(int k = 0; k < n; k++)
  {
    const float dist2 = (col.y - mean[k].x) * (col.y - mean[k].x) + (col.z - mean[k].y) * (col.z - mean[k].y);
    weight[k] = dist2 > 1.0e-6f ? dt_recip(dist2) : -1.0f; // direct hits marked as -1
    if(dist2 < mdist) mdist = dist2;
  }
  // correction in case of direct hits
  if(mdist < 1.0e-6f)
    for(int k = 0; k < n; k++) weight[k] = weight[k] < 0.0f ? 1.0f : 0.0f;
  float sum = 0.0f;
  for(int k = 0; k < n; k++) sum += weight[k];
  if(sum > 0.0f)
    for(int k = 0; k < n; k++) weight[k] = fp32_div(weight[k], sum);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void colormapping_histogram(uint3 gid : SV_DispatchThreadID,
                            uniform ImageIn in, uniform ImageOut out, uniform int width, uniform int height,
                            uniform float equalization, uniform StructuredBuffer<int> target_hist,
                            uniform StructuredBuffer<float> source_ihist)
{
  const int x = gid.x;
  const int y = gid.y;
  if(x >= width || y >= height) return;

  const float L = in.Areadpixel(x, y).x;
  const int bin = int(clamp(fp32_div(COLORMAPPING_HISTN * L, 100.0f), 0.0f, COLORMAPPING_HISTN - 1.0f));
  float dL = 0.5f * ((L * (1.0f - equalization) + source_ihist[target_hist[bin]] * equalization) - L) + 50.0f;
  dL = clamp(dL, 0.0f, 100.0f);
  out.write(int2(x, y), float4(dL, 0.0f, 0.0f, 0.0f));
}

[shader("compute")]
[numthreads(16, 16, 1)]
void colormapping_mapping(uint3 gid : SV_DispatchThreadID,
                          uniform ImageIn in, uniform ImageIn tmp, uniform ImageOut out,
                          uniform int width, uniform int height, uniform int clusters,
                          uniform StructuredBuffer<float2> target_mean, uniform StructuredBuffer<float2> source_mean,
                          uniform StructuredBuffer<float2> var_ratio, uniform StructuredBuffer<int> mapio)
{
  const int x = gid.x;
  const int y = gid.y;
  if(x >= width || y >= height) return;

  const float4 ipixel = in.Areadpixel(x, y);
  const float dL = tmp.Areadpixel(x, y).x;
  float weight[COLORMAPPING_MAXN];
  float4 opixel = float4(0.0f);

  opixel.x = 2.0f * (dL - 50.0f) + ipixel.x;
  opixel.x = clamp(opixel.x, 0.0f, 100.0f);

  _colormapping_clusters(ipixel, clusters, target_mean, weight);

  for(int c = 0; c < clusters; c++)
  {
    opixel.y += weight[c] * ((ipixel.y - target_mean[c].x) * var_ratio[c].x + source_mean[mapio[c]].x);
    opixel.z += weight[c] * ((ipixel.z - target_mean[c].y) * var_ratio[c].y + source_mean[mapio[c]].y);
  }
  // black has no chroma, as on the CPU (colormapping.c process)
  if(opixel.x <= 0.0f) opixel.y = opixel.z = 0.0f;
  opixel.w = ipixel.w;
  out.write(int2(x, y), opixel);
}

// the three OpenCL kernels of global tonemap in one, as only drago reads the
// parameters: 0 is reinhard, 1 filmic, 2 drago, as in the module's enum
[shader("compute")]
[numthreads(16, 16, 1)]
void global_tonemap(uint3 gid : SV_DispatchThreadID,
                    uniform ImageIn in, uniform ImageOut out, uniform int width, uniform int height,
                    uniform int op, uniform float4 parameters)
{
  const int x = gid.x;
  const int y = gid.y;
  if(x >= width || y >= height) return;

  float4 pixel = in.Areadpixel(x, y);
  const float l = pixel.x * 0.01f;

  if(op == 2)
  {
    const float eps = parameters.x;
    const float ldc = parameters.y;
    const float bl = parameters.z;
    const float lwmax = parameters.w;
    pixel.x = 100.0f * fp32_div(ldc * log(max(eps, l + 1.0f)),
                                 log(max(eps, 2.0f + (dtcl_pow(fp32_div(l, lwmax), bl)) * 8.0f)));
  }
  else if(op == 1)
  {
    const float m = max(0.0f, l - 0.004f);
    pixel.x = 100.0f * fp32_div(m * (6.2f * m + 0.5f), m * (6.2f * m + 1.7f) + 0.06f);
  }
  else
    pixel.x = 100.0f * fp32_div(l, 1.0f + l);

  out.write(int2(x, y), pixel);
}

// the largest L of each row, for drago's white point; the host takes the
// largest of them. pixelmax_first and pixelmax_second do this in OpenCL.
[shader("compute")]
[numthreads(16, 16, 1)]
void global_tonemap_rowmax(uint3 gid : SV_DispatchThreadID,
                           uniform ImageIn in, uniform RWStructuredBuffer<float> rowmax,
                           uniform int width, uniform int height)
{
  const int y = gid.y * 16 + gid.x;
  if(y >= height) return;

  float m = -float.maxValue;
  for(int x = 0; x < width; x++) m = max(m, in.Areadpixel(x, y).x);
  rowmax[y] = m;
}
