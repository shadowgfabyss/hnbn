#include "render/dx11/Dx11Renderer.h"

#include "core/Log.h"

#include <d3d11.h>
#include <dxgi1_5.h>
#include <d3dcompiler.h>
#include <dxgi.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <thread>

#include <DDSTextureLoader.h>
#include <DirectXTex.h>
#include <ScreenGrab.h>
#include <wincodec.h>

#include <glm/common.hpp>
#include <glm/geometric.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <glm/mat4x4.hpp>
#include <glm/matrix.hpp>

#include <imgui.h>
#include <imgui_impl_dx11.h>
#include <imgui_impl_glfw.h>

namespace shaiya {

namespace {

struct TransformConstants {
    glm::mat4 viewProj;
    glm::mat4 lightViewProj;
    glm::vec4 cameraPos;
    glm::vec4 sunDir;
    glm::vec4 sunColor;
    glm::vec4 ambientColor;
    glm::vec4 fogColor;
    glm::vec4 fogParams;
    glm::vec4 clipPlane;
};

struct TerrainConstants {
    glm::mat4 mvp;
    glm::mat4 lightViewProj;
    glm::vec4 tileSizes[2];
    glm::vec4 debugMode;
    glm::vec4 cameraPos;
    glm::vec4 sunDir;
    glm::vec4 sunColor;
    glm::vec4 ambientColor;
    glm::vec4 fogColor;
    glm::vec4 fogParams;
    glm::vec4 clipPlane;
};

struct ShadowConstants {
    glm::mat4 lightViewProj;
};

struct WaterConstants {
    glm::mat4 viewProj;
    glm::mat4 invProj;
    glm::mat4 view;
    glm::vec4 cameraPos;
    glm::vec4 sunDir;
    glm::vec4 sunColor;
    glm::vec4 shallowColor;
    glm::vec4 deepColor;
    glm::vec4 params;
    glm::vec4 screen;
    glm::vec4 fogColor;
};

struct ParticleConstants {
    glm::mat4 viewProj;
    glm::vec4 camRight;
    glm::vec4 camUp;
    glm::vec4 params;
};

struct EffectConstants {
    glm::mat4 viewProj;
    glm::mat4 world;
    glm::vec4 color;
    glm::vec4 params;
};

struct ParticleQuadVertex {
    glm::vec2 corner;
    glm::vec2 uv;
};

struct SkyConstants {
    glm::mat4 invViewProj;
    glm::vec4 cameraPos;
    glm::vec4 sunDir;
    glm::vec4 sunDiscColor;
    glm::vec4 zenithColor;
    glm::vec4 horizonColor;
    glm::vec4 fogColor;
    glm::vec4 params;
};

struct PostConstants {
    glm::vec4 texel;
    glm::vec4 tune;
    glm::vec4 grade;
    glm::vec4 sun;
    glm::mat4 invViewProj;
    glm::mat4 lightViewProj;
    glm::vec4 cameraPos;
    glm::vec4 sunDirWorld;
    glm::vec4 sunColor;
    glm::vec4 volParams;
    glm::mat4 proj;
    glm::mat4 invProj;
    glm::vec4 ssaoParams;
    glm::vec4 fogColor;
    glm::vec4 fogParams;
    glm::vec4 dofParams;
};

float LowSunFactor(const glm::vec3& sunDirection, float sunIntensity) {
    const float t = glm::clamp((0.30f - sunDirection.y) / 0.28f, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t) * glm::clamp(sunIntensity, 0.0f, 1.0f);
}

const char* kModelShader = R"(
cbuffer Transform : register(b0)
{
    float4x4 uViewProj;
    float4x4 uLightViewProj;
    float4 uCameraPos;
    float4 uSunDir;
    float4 uSunColor;
    float4 uAmbient;
    float4 uFogColor;
    float4 uFogParams;
    float4 uClipPlane;
};

Texture2D uTexture : register(t0);
Texture2D uShadowMap : register(t1);
SamplerState uSampler : register(s0);
SamplerComparisonState uShadowSamp : register(s1);

float3 ApplyAerial(float3 color, float3 worldPos)
{
    float dist = distance(worldPos, uCameraPos.xyz);
    float fogT = saturate((dist - uFogParams.x) / max(uFogParams.y - uFogParams.x, 1.0));
    float valley = saturate((34.0 - worldPos.y) / 42.0) * saturate((dist - 90.0) / 520.0);
    float lowSun = uFogParams.w;
    float horizon = saturate(1.0 - abs(normalize(worldPos - uCameraPos.xyz).y) * 2.8);
    fogT = saturate((1.0 - exp2(-fogT * fogT * lerp(8.0, 5.4, lowSun))) +
                    valley * lerp(0.24, 0.34, lowSun) + horizon * lowSun * 0.10);
    float desat = saturate(fogT * lerp(0.45, 0.32, lowSun));
    float luma = dot(color, float3(0.2126, 0.7152, 0.0722));
    color = lerp(color, float3(luma, luma, luma), desat);
    return lerp(color, uFogColor.rgb, fogT);
}

float ShadowFactor(float3 worldPos, float3 n)
{
    float4 lp = mul(uLightViewProj, float4(worldPos + n * 0.08, 1.0));
    lp.xyz /= lp.w;
    float2 uv = lp.xy * float2(0.5, -0.5) + 0.5;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || lp.z > 1.0)
    {
        return 1.0;
    }
    float depth = lp.z - 0.0008;
    float texel = 1.0 / 4096.0;
    float sum = 0.0;
    [unroll]
    for (int x = -1; x <= 1; ++x)
    {
        for (int y = -1; y <= 1; ++y)
        {
            sum += uShadowMap.SampleCmpLevelZero(uShadowSamp, uv + float2(x, y) * texel, depth);
        }
    }
    return sum / 9.0;
}

struct VSInput
{
    float3 pos : POSITION;
    float3 normal : NORMAL;
    float2 uv : TEXCOORD0;
    float4 world0 : TEXCOORD1;
    float4 world1 : TEXCOORD2;
    float4 world2 : TEXCOORD3;
    float4 world3 : TEXCOORD4;
};

struct VSOutput
{
    float4 pos : SV_Position;
    float3 normal : NORMAL;
    float2 uv : TEXCOORD0;
    float3 worldPos : TEXCOORD1;
};

VSOutput VSMain(VSInput input)
{
    float4 worldPos = input.world0 * input.pos.x + input.world1 * input.pos.y +
                      input.world2 * input.pos.z + input.world3;
    float3 worldNormal = input.world0.xyz * input.normal.x + input.world1.xyz * input.normal.y +
                         input.world2.xyz * input.normal.z;

    VSOutput output;
    output.pos = mul(uViewProj, worldPos);
    output.normal = worldNormal;
    output.uv = input.uv;
    output.worldPos = worldPos.xyz;
    return output;
}

float3 ShadeModel(VSOutput input, float3 albedoRgb)
{
    float len = length(input.normal);
    float3 n = len > 0.0001 ? input.normal / len : float3(0.0, 1.0, 0.0);
    float3 key = normalize(float3(0.4, 0.9, 0.3));
    float ndotl = saturate(dot(n, key));
    float shadow = (uAmbient.w > 0.5) ? lerp(1.0, ShadowFactor(input.worldPos, n), uSunDir.w) : 1.0;
    float ambient = uFogParams.z;
    float lit = ambient + (1.0 - ambient) * ndotl * shadow;
    float dayNight = lerp(0.30, 1.0, saturate(uSunDir.w));
    float3 color = albedoRgb * lit * dayNight;
    return ApplyAerial(color, input.worldPos);
}

float4 PSMain(VSOutput input) : SV_Target
{
    if (uClipPlane.y > 0.5 && dot(float4(input.worldPos, 1.0), uClipPlane) < 0.0)
    {
        discard;
    }
    float4 albedo = uTexture.Sample(uSampler, input.uv);
    float alpha = saturate((albedo.a - 0.33) / max(fwidth(albedo.a), 1e-4) + 0.5);
    if (alpha < 0.01)
    {
        discard;
    }
    return float4(ShadeModel(input, albedo.rgb), alpha);
}
)";

const char* kShadowShader = R"(
cbuffer Shadow : register(b0)
{
    float4x4 uLightViewProj;
};

Texture2D uTexture : register(t0);
SamplerState uSampler : register(s0);

struct ModelIn
{
    float3 pos : POSITION;
    float3 normal : NORMAL;
    float2 uv : TEXCOORD0;
    float4 w0 : TEXCOORD1;
    float4 w1 : TEXCOORD2;
    float4 w2 : TEXCOORD3;
    float4 w3 : TEXCOORD4;
};

struct ModelOut
{
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
};

ModelOut VSModel(ModelIn input)
{
    float4 worldPos = input.w0 * input.pos.x + input.w1 * input.pos.y + input.w2 * input.pos.z +
                      input.w3;
    ModelOut output;
    output.pos = mul(uLightViewProj, worldPos);
    output.uv = input.uv;
    return output;
}

void PSModel(ModelOut input)
{
    if (uTexture.Sample(uSampler, input.uv).a < 0.5)
    {
        discard;
    }
}

struct TerrainIn
{
    float3 pos : POSITION;
    float3 normal : NORMAL;
    float2 uv : TEXCOORD0;
    float layer : TEXCOORD1;
};

float4 VSTerrain(TerrainIn input) : SV_Position
{
    return mul(uLightViewProj, float4(input.pos, 1.0));
}
)";

const char* kTerrainShader = R"(
cbuffer Terrain : register(b0)
{
    float4x4 uMvp;
    float4x4 uLightViewProj;
    float4 uTileSizes[2];
    float4 uDebug;
    float4 uCameraPos;
    float4 uSunDir;
    float4 uSunColor;
    float4 uAmbient;
    float4 uFogColor;
    float4 uFogParams;
    float4 uClipPlane;
};

Texture2D uDetail[8] : register(t0);
Texture2D uAlpha[8] : register(t8);
Texture2D uLightmap : register(t16);
Texture2D uShadowMap : register(t17);
SamplerState uSampler : register(s0);
SamplerState uClamp : register(s1);
SamplerComparisonState uShadowSamp : register(s2);

float3 ApplyAerial(float3 color, float3 worldPos)
{
    float dist = distance(worldPos, uCameraPos.xyz);
    float fogT = saturate((dist - uFogParams.x) / max(uFogParams.y - uFogParams.x, 1.0));
    float valley = saturate((34.0 - worldPos.y) / 42.0) * saturate((dist - 90.0) / 520.0);
    float lowSun = uFogParams.w;
    float horizon = saturate(1.0 - abs(normalize(worldPos - uCameraPos.xyz).y) * 2.8);
    fogT = saturate((1.0 - exp2(-fogT * fogT * lerp(8.0, 5.4, lowSun))) +
                    valley * lerp(0.24, 0.34, lowSun) + horizon * lowSun * 0.10);
    float desat = saturate(fogT * lerp(0.45, 0.32, lowSun));
    float luma = dot(color, float3(0.2126, 0.7152, 0.0722));
    color = lerp(color, float3(luma, luma, luma), desat);
    return lerp(color, uFogColor.rgb, fogT);
}

float ShadowFactor(float3 worldPos, float3 n)
{
    float4 lp = mul(uLightViewProj, float4(worldPos + n * 0.08, 1.0));
    lp.xyz /= lp.w;
    float2 uv = lp.xy * float2(0.5, -0.5) + 0.5;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || lp.z > 1.0)
    {
        return 1.0;
    }
    float depth = lp.z - 0.0008;
    float texel = 1.0 / 4096.0;
    float sum = 0.0;
    [unroll]
    for (int x = -1; x <= 1; ++x)
    {
        for (int y = -1; y <= 1; ++y)
        {
            sum += uShadowMap.SampleCmpLevelZero(uShadowSamp, uv + float2(x, y) * texel, depth);
        }
    }
    return sum / 9.0;
}

struct VSInput
{
    float3 pos : POSITION;
    float3 normal : NORMAL;
    float2 uv : TEXCOORD0;
    float layer : TEXCOORD1;
};

struct VSOutput
{
    float4 pos : SV_Position;
    float2 tileUV : TEXCOORD0;
    float2 worldXZ : TEXCOORD1;
    float3 worldPos : TEXCOORD2;
    float3 normal : TEXCOORD3;
};

VSOutput VSMain(VSInput input)
{
    VSOutput output;
    output.pos = mul(uMvp, float4(input.pos, 1.0));
    output.tileUV = input.uv;
    output.worldXZ = input.pos.xz;
    output.worldPos = input.pos;
    output.normal = input.normal;
    return output;
}

float4 PSMain(VSOutput input) : SV_Target
{
    if (uClipPlane.y > 0.5 && dot(float4(input.worldPos, 1.0), uClipPlane) < 0.0)
    {
        discard;
    }
    float3 baseSum = float3(0.0, 0.0, 0.0);
    float3 detailSum = float3(0.0, 0.0, 0.0);
    float weight = 0.0;

    int layerCount = (int)uDebug.y;
    [unroll]
    for (int i = 0; i < 8; ++i)
    {
        if (i < layerCount)
        {
            float4 layer = uAlpha[i].Sample(uClamp, input.tileUV);
            float w = layer.a;
            float tile = max(uTileSizes[i >> 2][i & 3], 0.001);
            float3 detail = uDetail[i].Sample(uSampler, input.worldXZ / tile).rgb;
            baseSum += layer.rgb * w;
            detailSum += detail * w;
            weight += w;
        }
    }

    float3 base = weight > 0.001 ? baseSum / weight
                                 : uAlpha[0].Sample(uClamp, input.tileUV).rgb;
    float3 detail = weight > 0.001 ? detailSum / weight : float3(0.5, 0.5, 0.5);
    float3 light = uLightmap.Sample(uClamp, input.tileUV).rgb;

    if (uDebug.x > 0.5 && uDebug.x < 1.5) { return float4(base, 1.0); }
    if (uDebug.x > 1.5 && uDebug.x < 2.5) { return float4(detail, 1.0); }
    if (uDebug.x > 2.5 && uDebug.x < 3.5) { return float4(light, 1.0); }

    float3 albedo = saturate(2.0 * base * detail);
    float greenPush = saturate(albedo.g - max(albedo.r, albedo.b) * 1.18);
    albedo = lerp(albedo, float3(albedo.r * 1.04, albedo.g * 0.84, albedo.b * 0.92), greenPush * 0.42);
    float3 tn = length(input.normal) > 0.0001 ? normalize(input.normal) : float3(0.0, 1.0, 0.0);
    float sf = (uDebug.z > 0.5) ? ShadowFactor(input.worldPos, tn) : 1.0;
    float shadowMul = lerp(uFogParams.z, 1.0, sf);
    shadowMul = lerp(1.0, shadowMul, uSunDir.w);
    float dayNight = lerp(0.30, 1.0, saturate(uSunDir.w));
    float3 color = albedo * light * shadowMul * dayNight;
    color = ApplyAerial(color, input.worldPos);
    return float4(color, 1.0);
}
)";

const char* kSkyShader = R"(
cbuffer Sky : register(b0)
{
    float4x4 uInvViewProj;
    float4 uCameraPos;
    float4 uSunDir;
    float4 uSunDiscColor;
    float4 uZenithColor;
    float4 uHorizonColor;
    float4 uFogColor;
    float4 uParams;
};

Texture2D uSkyA : register(t0);
Texture2D uSkyB : register(t1);
Texture2D uCloudA : register(t2);
Texture2D uCloudB : register(t3);
SamplerState uSampler : register(s0);

struct VSOutput
{
    float4 pos : SV_Position;
    float2 ndc : TEXCOORD0;
};

VSOutput VSMain(uint id : SV_VertexID)
{
    VSOutput output;
    float2 uv = float2((id << 1) & 2, id & 2);
    output.ndc = uv * float2(2.0, -2.0) + float2(-1.0, 1.0);
    output.pos = float4(output.ndc, 1.0, 1.0);
    return output;
}

float4 PSMain(VSOutput input) : SV_Target
{
    float4 worldH = mul(uInvViewProj, float4(input.ndc, 1.0, 1.0));
    float3 rayDir = normalize(worldH.xyz / worldH.w - uCameraPos.xyz);
    float3 L = normalize(uSunDir.xyz);
    float sunI = uSunDir.w;

    float h = rayDir.y;
    float up = saturate(h);

    float grad = pow(1.0 - up, 3.0);
    float3 sky = lerp(uZenithColor.rgb, uHorizonColor.rgb, grad);

    if (uParams.z > 0.5)
    {
        float v = saturate(1.0 - up);
        float3 ta = uSkyA.Sample(uSampler, float2(0.5, v)).rgb;
        float3 tb = uSkyB.Sample(uSampler, float2(0.5, v)).rgb;
        float3 tex = lerp(ta, tb, uParams.x);
        float texW = pow(1.0 - up, 1.5) * 0.45;
        sky = lerp(sky, tex, texW);
    }

    float sd = dot(rayDir, L);
    float sun = saturate(sd);
    float lowSun = saturate((0.34 - L.y) / 0.34) * sunI;
    float horizonGlow = pow(1.0 - up, lerp(3.0, 1.7, lowSun)) * pow(sun * 0.5 + 0.5, 6.0);
    sky += uSunDiscColor.rgb * horizonGlow * lerp(0.35, 0.78, lowSun) * sunI;
    float mie = pow(sun, 8.0) * 0.4 + pow(sun, 64.0) * 0.6;
    sky += uSunDiscColor.rgb * mie * sunI;

    if (uParams.w > 0.5 && h > 0.02)
    {
        float2 cuv = rayDir.xz / h * 0.12;
        cuv += float2(uParams.y, uParams.y * 0.6);
        float4 ca = uCloudA.Sample(uSampler, cuv);
        float4 cb = uCloudB.Sample(uSampler, cuv);
        float4 cloud = lerp(ca, cb, uParams.x);
        float coverage = cloud.a * saturate((h - 0.02) * 4.0);
        float3 cloudColor = cloud.rgb * uSunDiscColor.rgb * (0.5 + 0.5 * sunI);
        sky = lerp(sky, cloudColor, coverage);
    }

    float disc = smoothstep(0.9996, 0.9998, sd);
    float corona = pow(sun, 180.0) * lowSun;
    sky += uSunDiscColor.rgb * (disc * 3.0 + corona * 1.6) * sunI;

    sky = lerp(sky, uFogColor.rgb, saturate(-h * 3.0));

    return float4(sky, 1.0);
}
)";

const char* kWaterShader = R"(
cbuffer Water : register(b0)
{
    float4x4 uViewProj;
    float4x4 uInvProj;
    float4x4 uView;
    float4 uCameraPos;
    float4 uSunDir;
    float4 uSunColor;
    float4 uShallow;
    float4 uDeep;
    float4 uParams;
    float4 uScreen;
    float4 uFogColor;
};

Texture2D uReflection : register(t0);
Texture2DMS<float> uDepthMS : register(t1);
SamplerState uSamp : register(s0);

struct VSInput
{
    float3 pos : POSITION;
    float3 normal : NORMAL;
    float2 uv : TEXCOORD0;
};

struct VSOutput
{
    float4 pos : SV_Position;
    float3 worldPos : TEXCOORD0;
    float4 screenPos : TEXCOORD1;
};

VSOutput VSMain(VSInput input)
{
    VSOutput output;
    float3 wp = float3(input.pos.x, uParams.w, input.pos.z);
    output.worldPos = wp;
    output.pos = mul(uViewProj, float4(wp, 1.0));
    output.screenPos = output.pos;
    return output;
}

float ViewZFromDepth(float2 uv, float depth)
{
    float2 ndc = uv * float2(2.0, -2.0) + float2(-1.0, 1.0);
    float4 h = mul(uInvProj, float4(ndc, depth, 1.0));
    return h.z / h.w;
}

float4 PSMain(VSOutput input) : SV_Target
{
    float2 screenUV = input.screenPos.xy / input.screenPos.w * float2(0.5, -0.5) + float2(0.5, 0.5);
    float t = uParams.x;

    float2 xz = input.worldPos.xz;
    float2 d0 = normalize(float2(0.86, 0.51));
    float2 d1 = normalize(float2(-0.42, 0.91));
    float2 d2 = normalize(float2(0.20, -0.98));
    float2 d3 = normalize(float2(-0.94, -0.34));
    float phase0 = dot(xz, d0) * 0.095 + t * 0.80;
    float phase1 = dot(xz, d1) * 0.155 + t * 1.15;
    float phase2 = dot(xz, d2) * 0.045 + t * 0.38;
    float phase3 = dot(xz, d3) * 0.260 + t * 1.85;
    float slope0 = cos(phase0) * 0.090;
    float slope1 = cos(phase1) * 0.048;
    float slope2 = cos(phase2) * 0.105;
    float slope3 = cos(phase3) * 0.028;
    float2 slope = d0 * slope0 + d1 * slope1 + d2 * slope2 + d3 * slope3;
    slope *= 1.25;
    float3 n = normalize(float3(slope.x, 1.0, slope.y));

    float3 viewDir = normalize(uCameraPos.xyz - input.worldPos);
    float3 body = lerp(float3(0.030, 0.100, 0.105), float3(0.060, 0.155, 0.150), uSunDir.w);
    float3 skySheen = lerp(uFogColor.rgb * 0.50, uFogColor.rgb * 0.78, uSunDir.w);
    float3 waterBody = lerp(body, skySheen, 0.18);
    float lowSun = saturate((0.34 - uSunDir.y) / 0.34) * uSunDir.w;

    float lightWrap = saturate(dot(n, normalize(uSunDir.xyz)) * 0.28 + 0.72);
    waterBody *= lerp(0.80, 1.05, lightWrap * uSunDir.w);

    float reflective = uScreen.z;
    float2 reflectionUv = clamp(screenUV + n.xz * 0.030 * reflective, 0.002, 0.998);
    float3 reflection = uReflection.Sample(uSamp, reflectionUv).rgb;
    float3 skyFallback = lerp(uFogColor.rgb * 0.42, uFogColor.rgb * 0.72, uSunDir.w);
    reflection = lerp(skyFallback, reflection, reflective);

    float reflectionWeight = 0.38 * reflective;
    float3 color = lerp(waterBody, reflection, reflectionWeight);
    float waveBands = sin(phase0) * 0.38 + sin(phase1) * 0.26 + sin(phase2) * 0.22 + sin(phase3) * 0.14;
    color *= 1.0 + waveBands * 0.055;

    float3 L = normalize(uSunDir.xyz);
    float3 halfv = normalize(L + viewDir);
    float specTight = pow(saturate(dot(n, halfv)), 650.0) * uSunDir.w;
    float specSoft = pow(saturate(dot(n, halfv)), 120.0) * uSunDir.w;
    float sunPath = pow(saturate(dot(normalize(input.worldPos.xz - uCameraPos.xz), normalize(-L.xz))), 18.0);
    float glitter = pow(saturate(dot(n, halfv)), 46.0) * sunPath * lowSun;
    float crest = saturate((sin(phase0) * 0.45 + sin(phase1) * 0.30 + sin(phase3) * 0.25) * 0.5 + 0.5);
    crest = pow(crest, 4.0) * 0.115 * uSunDir.w;
    color += uSunColor.rgb * (specTight * 0.28 + specSoft * 0.065 + glitter * 0.42 + crest);

    float dist = distance(input.worldPos, uCameraPos.xyz);
    float fogT = saturate((dist - 180.0) / 850.0);
    fogT = 1.0 - exp2(-fogT * fogT * 5.0);
    color = lerp(color, uFogColor.rgb, fogT * lerp(0.36, 0.28, lowSun) * uScreen.w);

    return float4(color, 1.0);
}
)";

const char* kParticleShader = R"(
cbuffer Particle : register(b0)
{
    float4x4 uViewProj;
    float4 uCamRight;
    float4 uCamUp;
    float4 uParams;
};

Texture2D uTex : register(t0);
SamplerState uSamp : register(s0);

struct VSInput
{
    float2 corner : POSITION;
    float2 uv : TEXCOORD0;
    float4 centerSize : TEXCOORD1;
    float4 color : TEXCOORD2;
    float4 params : TEXCOORD3;
};

struct VSOutput
{
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
    float4 color : TEXCOORD1;
    float4 params : TEXCOORD2;
};

VSOutput VSMain(VSInput input)
{
    VSOutput output;
    float s = sin(input.params.x);
    float c = cos(input.params.x);
    float2 corner = float2(input.corner.x * c - input.corner.y * s,
                           input.corner.x * s + input.corner.y * c);
    float2 size = input.params.yz;
    if (size.x <= 0.0 || size.y <= 0.0)
    {
        size = input.centerSize.ww;
    }
    float3 world = input.centerSize.xyz
        + uCamRight.xyz * corner.x * size.x
        + uCamUp.xyz * corner.y * size.y;
    output.pos = mul(uViewProj, float4(world, 1.0));
    output.uv = input.uv;
    output.color = input.color;
    output.params = input.params;
    return output;
}

float4 PSMain(VSOutput input) : SV_Target
{
    float2 uv = input.uv;
    if (input.params.w > 1.5 && input.params.w < 2.5)
    {
        uv.y = frac(uv.y + uParams.y);
    }
    float4 tex = uTex.Sample(uSamp, uv);
    float4 color = tex * input.color;
    if (uParams.x > 0.5)
    {
        if (input.params.w > 2.5)
        {
            float2 centered = input.uv - float2(0.5, 0.5);
            float radial = 1.0 - saturate((length(centered) - 0.12) / 0.36);
            float warmCore = saturate((color.g + color.b * 0.35 - color.r * 0.22 - 0.045) * 5.5);
            float whiteHot = saturate((min(color.r, color.g) - 0.18) * 3.5);
            float alpha = saturate(tex.a * max(warmCore, whiteHot) * radial * input.color.a);
            color.rgb *= alpha * 1.85;
            color.a = alpha;
        }
        else if (input.params.w > 0.5)
        {
            float alpha = tex.a * input.color.a;
            color.rgb *= alpha * 2.0;
            color.a = alpha;
        }
        else
        {
            float alpha = tex.a * input.color.a;
            color.rgb *= alpha;
            color.a = alpha;
        }
    }
    return color;
}
)";

const char* kEffectMeshShader = R"(
cbuffer Effect : register(b0)
{
    float4x4 uViewProj;
    float4x4 uWorld;
    float4 uColor;
    float4 uParams;
};

Texture2D uTexture : register(t0);
SamplerState uSampler : register(s0);

struct VSInput
{
    float3 pos : POSITION;
    float3 normal : NORMAL;
    float2 uv : TEXCOORD0;
};

struct VSOutput
{
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
};

VSOutput VSMain(VSInput input)
{
    VSOutput output;
    float4 worldPos = mul(uWorld, float4(input.pos, 1.0));
    output.pos = mul(uViewProj, worldPos);
    output.uv = input.uv;
    output.uv.y = frac(output.uv.y + uParams.x);
    return output;
}

float4 PSMain(VSOutput input) : SV_Target
{
    float4 tex = uTexture.Sample(uSampler, input.uv);
    float3 rgb = tex.rgb * uColor.rgb;
    float mask = saturate((max(max(rgb.r, rgb.g), rgb.b) - 0.015) * 10.0);
    float alpha = saturate(tex.a * uColor.a * mask);
    rgb *= alpha * uParams.y;
    return float4(rgb, alpha);
}
)";

const char* kPostShader = R"(
cbuffer Post : register(b0)
{
    float4 uTexel;
    float4 uTune;
    float4 uGrade;
    float4 uSun;
    float4x4 uInvViewProj;
    float4x4 uLightViewProj;
    float4 uCameraPos;
    float4 uSunDirWorld;
    float4 uSunColor;
    float4 uVolParams;
    float4x4 uProj;
    float4x4 uInvProj;
    float4 uSsaoParams;
    float4 uFogColor;
    float4 uFogParams;
    float4 uDofParams;
};

Texture2D uScene : register(t0);
Texture2D uBloom : register(t1);
Texture2D uGodRays : register(t2);
Texture2DMS<float> uDepthMS : register(t3);
Texture2D uShadowDepth : register(t4);
Texture2D uAo : register(t5);
SamplerState uSamp : register(s0);

float3 ViewPosFromDepth(float2 uv, float depth)
{
    float2 ndc = uv * float2(2.0, -2.0) + float2(-1.0, 1.0);
    float4 h = mul(uInvProj, float4(ndc, depth, 1.0));
    return h.xyz / h.w;
}

struct VSOutput
{
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
};

VSOutput VSMain(uint id : SV_VertexID)
{
    VSOutput output;
    float2 t = float2((id << 1) & 2, id & 2);
    output.uv = t;
    output.pos = float4(t * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    return output;
}

float4 PSBright(VSOutput input) : SV_Target
{
    float3 c = uScene.Sample(uSamp, input.uv).rgb;
    float l = dot(c, float3(0.2126, 0.7152, 0.0722));
    float k = max(l - uTune.x, 0.0) / max(l, 0.0001);
    return float4(c * k, 1.0);
}

float4 PSBlur(VSOutput input) : SV_Target
{
    float2 d = uTexel.xy * uTexel.zw;
    float3 sum = uScene.Sample(uSamp, input.uv).rgb * 0.227027;
    sum += uScene.Sample(uSamp, input.uv + d * 1.0).rgb * 0.1945946;
    sum += uScene.Sample(uSamp, input.uv - d * 1.0).rgb * 0.1945946;
    sum += uScene.Sample(uSamp, input.uv + d * 2.0).rgb * 0.1216216;
    sum += uScene.Sample(uSamp, input.uv - d * 2.0).rgb * 0.1216216;
    sum += uScene.Sample(uSamp, input.uv + d * 3.0).rgb * 0.0540541;
    sum += uScene.Sample(uSamp, input.uv - d * 3.0).rgb * 0.0540541;
    sum += uScene.Sample(uSamp, input.uv + d * 4.0).rgb * 0.0162162;
    sum += uScene.Sample(uSamp, input.uv - d * 4.0).rgb * 0.0162162;
    return float4(sum, 1.0);
}

float4 PSGodRays(VSOutput input) : SV_Target
{
    float sunI = uSunDirWorld.w;
    if (sunI <= 0.001)
    {
        return float4(0.0, 0.0, 0.0, 1.0);
    }

    int2 px = int2(input.uv * uVolParams.xy);
    float depth = uDepthMS.Load(px, 0);

    float2 ndc = input.uv * float2(2.0, -2.0) + float2(-1.0, 1.0);
    float4 worldH = mul(uInvViewProj, float4(ndc, depth, 1.0));
    float3 worldPos = worldH.xyz / worldH.w;

    float3 rayVec = worldPos - uCameraPos.xyz;
    float rayLen = length(rayVec);
    float3 rayDir = rayVec / max(rayLen, 0.0001);

    float maxDist = min(rayLen, uVolParams.z);
    const int steps = 32;
    float stepLen = maxDist / float(steps);

    float3 L = normalize(uSunDirWorld.xyz);
    float vl = saturate(dot(rayDir, L));
    float phase = pow(vl, 5.0) * 0.65 + pow(vl, 24.0) * 0.35;
    if (phase <= 0.002)
    {
        return float4(0.0, 0.0, 0.0, 1.0);
    }

    float dither = frac(sin(dot(input.uv, float2(12.9898, 78.233))) * 43758.5453);
    float3 pos = uCameraPos.xyz + rayDir * stepLen * dither;

    float accum = 0.0;
    [loop]
    for (int i = 0; i < steps; ++i)
    {
        float4 lp = mul(uLightViewProj, float4(pos, 1.0));
        lp.xyz /= lp.w;
        float2 suv = lp.xy * float2(0.5, -0.5) + 0.5;
        float lit = 1.0;
        if (suv.x >= 0.0 && suv.x <= 1.0 && suv.y >= 0.0 && suv.y <= 1.0 && lp.z <= 1.0)
        {
            float sd = uShadowDepth.SampleLevel(uSamp, suv, 0).r;
            lit = (lp.z - 0.0015) <= sd ? 1.0 : 0.0;
        }
        float lowMist = saturate((42.0 - pos.y) / 52.0);
        float horizonMist = saturate(1.0 - abs(rayDir.y) * 2.6);
        float distanceMist = saturate(length(pos - uCameraPos.xyz) / uVolParams.z);
        float density = 0.45 + lowMist * 0.80 + horizonMist * 0.55 + distanceMist * 0.20;
        accum += lit * density;
        pos += rayDir * stepLen;
    }
    accum /= float(steps);

    float intensity = accum * phase * uSunColor.w * sunI * uVolParams.w * 1.55;
    float3 rayColor = lerp(uFogColor.rgb, uSunColor.rgb, 0.58 + 0.32 * sunI);
    return float4(rayColor * intensity, 1.0);
}

float4 PSSsao(VSOutput input) : SV_Target
{
    int2 px = int2(input.uv * uVolParams.xy);
    float depth = uDepthMS.Load(px, 0);
    if (depth <= 0.0)
    {
        return float4(1.0, 1.0, 1.0, 1.0);
    }

    float3 P = ViewPosFromDepth(input.uv, depth);
    float3 dPdx = ddx(P);
    float3 dPdy = ddy(P);
    float edge = max(length(dPdx), length(dPdy));
    float edgeLimit = abs(P.z) * 0.05 + 0.3;
    float edgeWeight = 1.0 - smoothstep(edgeLimit * 0.5, edgeLimit, edge);
    float3 N = normalize(cross(dPdx, dPdy));
    if (dot(N, -P) < 0.0)
    {
        N = -N;
    }

    const float3 kernel[16] = {
        float3( 0.53, 0.18, 0.83), float3(-0.62, 0.41, 0.67),
        float3( 0.12,-0.74, 0.66), float3(-0.33,-0.28, 0.90),
        float3( 0.81,-0.36, 0.46), float3(-0.77,-0.51, 0.38),
        float3( 0.44, 0.69, 0.57), float3(-0.19, 0.86, 0.47),
        float3( 0.66, 0.49, 0.57), float3(-0.51, 0.13, 0.85),
        float3( 0.28,-0.55, 0.79), float3(-0.84, 0.27, 0.47),
        float3( 0.07, 0.33, 0.94), float3(-0.39,-0.71, 0.58),
        float3( 0.72,-0.13, 0.68), float3(-0.24, 0.59, 0.77)
    };

    float radius = uSsaoParams.x;
    float bias = uSsaoParams.y;

    float occlusion = 0.0;
    [loop]
    for (int i = 0; i < 16; ++i)
    {
        float3 dir = kernel[i];
        dir *= sign(dot(dir, N));
        float3 samplePos = P + dir * radius;

        float4 clip = mul(uProj, float4(samplePos, 1.0));
        clip.xyz /= clip.w;
        float2 suv = clip.xy * float2(0.5, -0.5) + 0.5;
        if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0)
        {
            continue;
        }

        int2 spx = int2(suv * uVolParams.xy);
        float sdepth = uDepthMS.Load(spx, 0);
        float sampleZ = ViewPosFromDepth(suv, sdepth).z;

        float rangeCheck = smoothstep(0.0, 1.0, radius / max(abs(P.z - sampleZ), 0.0001));
        occlusion += (sampleZ < samplePos.z - bias ? 1.0 : 0.0) * rangeCheck;
    }

    float ao = 1.0 - (occlusion / 16.0) * uSsaoParams.z * edgeWeight;
    ao = pow(saturate(ao), 1.6);
    return float4(ao, ao, ao, 1.0);
}

float4 PSSsaoBlur(VSOutput input) : SV_Target
{
    float2 texel = uTexel.xy;
    float sum = 0.0;
    [unroll]
    for (int x = -2; x <= 2; ++x)
    {
        for (int y = -2; y <= 2; ++y)
        {
            sum += uScene.Sample(uSamp, input.uv + float2(x, y) * texel).r;
        }
    }
    float ao = sum / 25.0;
    return float4(ao, ao, ao, 1.0);
}

float3 AcesTonemap(float3 x)
{
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return saturate((x * (a * x + b)) / (x * (c * x + d) + e));
}

float3 FilmicGrade(float3 c)
{
    float l = dot(c, float3(0.2126, 0.7152, 0.0722));
    float lowSun = saturate((0.34 - uSunDirWorld.y) / 0.34) * uSunDirWorld.w;
    float greenPush = saturate(c.g - max(c.r, c.b) * 1.12);
    c = lerp(c, float3(c.r * 1.05, c.g * 0.88, c.b * 0.94), greenPush * 0.34);
    float shadow = 1.0 - smoothstep(0.10, 0.55, l);
    float highlight = smoothstep(0.48, 1.0, l);
    c = lerp(c, c * lerp(float3(0.90, 0.96, 1.04), uFogColor.rgb + 0.20, 0.22),
             shadow * lerp(0.20, 0.28, lowSun));
    c = lerp(c, c * lerp(float3(1.06, 1.02, 0.94), uSunColor.rgb, 0.34),
             highlight * lerp(0.16, 0.28, lowSun));
    float3 warmHighlights = float3(c.r * 1.07, c.g * 1.015, c.b * 0.94);
    c = lerp(c, warmHighlights, highlight * lowSun * 0.18);
    float sat = 0.92 - greenPush * 0.10 + highlight * 0.04 + lowSun * 0.035;
    c = lerp(float3(l, l, l), c, sat);
    c = saturate((c - 0.5) * lerp(1.07, 1.12, lowSun) + 0.5);
    return c;
}

float4 PSComposite(VSOutput input) : SV_Target
{
    float3 scene = uScene.Sample(uSamp, input.uv).rgb;
    float3 bloom = uBloom.Sample(uSamp, input.uv).rgb;
    float3 godrays = uGodRays.Sample(uSamp, input.uv).rgb;
    float ao = uAo.Sample(uSamp, input.uv).r;
    if (uSsaoParams.w < 0.0) { return float4(ao, ao, ao, 1.0); }
    float3 focusedScene = scene;

    int2 px = int2(input.uv * uVolParams.xy);
    float depth = uDepthMS.Load(px, 0);
    float dofWeight = 0.0;
    if (uDofParams.x > 0.5 && depth > 0.0)
    {
        float3 viewPos = ViewPosFromDepth(input.uv, depth);
        float viewDist = length(viewPos);
        dofWeight = saturate((viewDist - uDofParams.y) / max(uDofParams.z - uDofParams.y, 1.0)) * uDofParams.w;
        dofWeight = smoothstep(0.0, 1.0, dofWeight);
        if (dofWeight > 0.001)
        {
            float2 r = (1.0 / uVolParams.xy) * (2.0 + dofWeight * 14.0);
            float3 blur = scene * 0.25;
            blur += uScene.Sample(uSamp, input.uv + float2( r.x, 0.0)).rgb * 0.09375;
            blur += uScene.Sample(uSamp, input.uv + float2(-r.x, 0.0)).rgb * 0.09375;
            blur += uScene.Sample(uSamp, input.uv + float2(0.0,  r.y)).rgb * 0.09375;
            blur += uScene.Sample(uSamp, input.uv + float2(0.0, -r.y)).rgb * 0.09375;
            blur += uScene.Sample(uSamp, input.uv + float2( r.x,  r.y)).rgb * 0.09375;
            blur += uScene.Sample(uSamp, input.uv + float2(-r.x,  r.y)).rgb * 0.09375;
            blur += uScene.Sample(uSamp, input.uv + float2( r.x, -r.y)).rgb * 0.09375;
            blur += uScene.Sample(uSamp, input.uv + float2(-r.x, -r.y)).rgb * 0.09375;
            focusedScene = lerp(scene, blur, dofWeight);
        }
    }
    float3 hdr = focusedScene * uTune.z * ao + bloom * uTune.y + godrays;
    if (depth > 0.0 && uFogParams.z > 0.5)
    {
        float2 ndc = input.uv * float2(2.0, -2.0) + float2(-1.0, 1.0);
        float4 worldH = mul(uInvViewProj, float4(ndc, depth, 1.0));
        float3 worldPos = worldH.xyz / worldH.w;
        float dist = distance(worldPos, uCameraPos.xyz);
        float fogT = saturate((dist - uFogParams.x) / max(uFogParams.y - uFogParams.x, 1.0));
        float lowSun = saturate((0.34 - uSunDirWorld.y) / 0.34) * uSunDirWorld.w;
        float lowMist = saturate((45.0 - worldPos.y) / 58.0) * saturate((dist - 55.0) / 460.0);
        float horizonMist = saturate(1.0 - abs(normalize(worldPos - uCameraPos.xyz).y) * 3.0);
        fogT = saturate((1.0 - exp2(-fogT * fogT * lerp(10.0, 6.5, lowSun))) +
                        lowMist * lerp(0.30, 0.38, lowSun) + horizonMist * lowSun * 0.08);
        hdr = lerp(hdr, uFogColor.rgb, fogT);
    }

    float3 ldr = lerp(saturate(hdr), AcesTonemap(hdr), 0.25);
    ldr = FilmicGrade(ldr);
    ldr = saturate((ldr - 0.5) * uTune.w + 0.5);
    float l = dot(ldr, float3(0.2126, 0.7152, 0.0722));
    ldr = lerp(float3(l, l, l), ldr, uGrade.x);
    ldr *= uGrade.yzw;
    return float4(ldr, 1.0);
}

float4 PSComposeSimple(VSOutput input) : SV_Target
{
    float3 hdr = uScene.Sample(uSamp, input.uv).rgb;
    float3 ldr = lerp(saturate(hdr), AcesTonemap(hdr), 0.25);
    ldr = FilmicGrade(ldr);
    ldr = saturate((ldr - 0.5) * uTune.w + 0.5);
    float l = dot(ldr, float3(0.2126, 0.7152, 0.0722));
    ldr = lerp(float3(l, l, l), ldr, uGrade.x);
    ldr *= uGrade.yzw;
    return float4(ldr, 1.0);
}
)";

void ThrowIfFailed(HRESULT hr, const char* what) {
    if (FAILED(hr)) {
        Fatal(std::string("DX11 call failed: ") + what);
    }
}

Microsoft::WRL::ComPtr<ID3DBlob> CompileShader(const char* source, const char* entry,
                                               const char* target) {
    UINT flags = D3DCOMPILE_ENABLE_STRICTNESS;
#if defined(_DEBUG)
    flags |= D3DCOMPILE_DEBUG | D3DCOMPILE_SKIP_OPTIMIZATION;
#endif

    Microsoft::WRL::ComPtr<ID3DBlob> blob;
    Microsoft::WRL::ComPtr<ID3DBlob> errors;
    const HRESULT hr = D3DCompile(source, std::strlen(source), nullptr, nullptr, nullptr, entry,
                                  target, flags, 0, blob.GetAddressOf(), errors.GetAddressOf());
    if (FAILED(hr)) {
        std::string message = "Shader compile failed";
        if (errors) {
            message += ": ";
            message.append(static_cast<const char*>(errors->GetBufferPointer()), errors->GetBufferSize());
        }
        Fatal(message);
    }
    return blob;
}

}

Dx11Renderer::Dx11Renderer(HWND window, int width, int height)
    : m_width(width), m_height(height) {
    CreateDeviceAndSwapChain(window);
    CreateBackBufferTargets();
    CreateOffscreenTargets();
    CreatePipeline();
    CreateTerrainPipeline();
    CreateSkyPipeline();
    CreateShadowResources();
    CreateWaterPipeline();
    CreateParticlePipeline();
    CreateEffectPipeline();
    CreatePostPipeline();
}

Dx11Renderer::~Dx11Renderer() {
    ImGuiShutdown();
}

void Dx11Renderer::ImGuiInit(GLFWwindow* window) {
    if (m_imguiInitialized) {
        return;
    }
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGui::StyleColorsDark();
    ImGui_ImplGlfw_InitForOther(window, true);
    ImGui_ImplDX11_Init(m_device.Get(), m_context.Get());
    m_imguiInitialized = true;
}

void Dx11Renderer::ImGuiBeginFrame() {
    if (!m_imguiInitialized) {
        return;
    }
    ImGui_ImplDX11_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();
}

void Dx11Renderer::ImGuiEndFrame() {
    if (!m_imguiInitialized) {
        return;
    }
    ImGui::Render();
}

void Dx11Renderer::ImGuiShutdown() {
    if (!m_imguiInitialized) {
        return;
    }
    ImGui_ImplDX11_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    m_imguiInitialized = false;
}

void Dx11Renderer::CreateDeviceAndSwapChain(HWND window) {
    DXGI_SWAP_CHAIN_DESC desc = {};
    desc.BufferDesc.Width = static_cast<UINT>(m_width);
    desc.BufferDesc.Height = static_cast<UINT>(m_height);
    desc.BufferDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.BufferDesc.RefreshRate.Numerator = 60;
    desc.BufferDesc.RefreshRate.Denominator = 1;
    desc.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    desc.OutputWindow = window;
    desc.SampleDesc.Count = 1;
    desc.SampleDesc.Quality = 0;
    desc.Windowed = TRUE;

    UINT flags = 0;
#if defined(_DEBUG)
    flags |= D3D11_CREATE_DEVICE_DEBUG;
#endif

    const D3D_FEATURE_LEVEL requested[] = { D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0 };
    D3D_FEATURE_LEVEL obtained = D3D_FEATURE_LEVEL_11_0;

    auto create = [&](UINT createFlags) -> HRESULT {
        return D3D11CreateDeviceAndSwapChain(
            nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, createFlags, requested,
            static_cast<UINT>(std::size(requested)), D3D11_SDK_VERSION, &desc,
            m_swapChain.GetAddressOf(), m_device.GetAddressOf(), &obtained, m_context.GetAddressOf());
    };
    auto tryCreate = [&](UINT createFlags) -> HRESULT {
        HRESULT hr = create(createFlags);
        if (FAILED(hr) && (createFlags & D3D11_CREATE_DEVICE_DEBUG)) {
            hr = create(createFlags & ~D3D11_CREATE_DEVICE_DEBUG);
        }
        return hr;
    };

    desc.BufferCount = 2;
    desc.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    desc.Flags = DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING;
    HRESULT hr = tryCreate(flags);
    if (SUCCEEDED(hr)) {
        m_allowTearing = true;
        m_swapFlags = DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING;
        return;
    }

    desc.Flags = 0;
    hr = tryCreate(flags);
    if (SUCCEEDED(hr)) {
        m_allowTearing = false;
        m_swapFlags = 0;
        return;
    }

    desc.BufferCount = 1;
    desc.SwapEffect = DXGI_SWAP_EFFECT_DISCARD;
    desc.Flags = 0;
    hr = tryCreate(flags);
    m_allowTearing = false;
    m_swapFlags = 0;
    ThrowIfFailed(hr, "D3D11CreateDeviceAndSwapChain");
}

void Dx11Renderer::CreateBackBufferTargets() {
    ComPtr<ID3D11Texture2D> backBuffer;
    ThrowIfFailed(m_swapChain->GetBuffer(0, IID_PPV_ARGS(backBuffer.GetAddressOf())), "GetBuffer");
    ThrowIfFailed(
        m_device->CreateRenderTargetView(backBuffer.Get(), nullptr, m_renderTarget.GetAddressOf()),
        "CreateRenderTargetView");
}

void Dx11Renderer::ReleaseBackBufferTargets() {
    m_context->OMSetRenderTargets(0, nullptr, nullptr);
    m_renderTarget.Reset();
}

void Dx11Renderer::CreateOffscreenTargets() {
    const DXGI_FORMAT hdrFormat = DXGI_FORMAT_R16G16B16A16_FLOAT;

    UINT quality = 0;
    if (FAILED(m_device->CheckMultisampleQualityLevels(hdrFormat, m_sampleCount, &quality)) ||
        quality == 0) {
        m_sampleCount = 1;
    }

    D3D11_TEXTURE2D_DESC colorDesc = {};
    colorDesc.Width = static_cast<UINT>(m_width);
    colorDesc.Height = static_cast<UINT>(m_height);
    colorDesc.MipLevels = 1;
    colorDesc.ArraySize = 1;
    colorDesc.Format = hdrFormat;
    colorDesc.SampleDesc.Count = m_sampleCount;
    colorDesc.Usage = D3D11_USAGE_DEFAULT;
    colorDesc.BindFlags = D3D11_BIND_RENDER_TARGET;
    ThrowIfFailed(m_device->CreateTexture2D(&colorDesc, nullptr, m_sceneColorMs.GetAddressOf()),
                  "CreateTexture2D sceneColorMs");
    ThrowIfFailed(
        m_device->CreateRenderTargetView(m_sceneColorMs.Get(), nullptr, m_sceneColorRtv.GetAddressOf()),
        "CreateRTV sceneColorMs");

    D3D11_TEXTURE2D_DESC resolvedDesc = colorDesc;
    resolvedDesc.SampleDesc.Count = 1;
    resolvedDesc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    ThrowIfFailed(m_device->CreateTexture2D(&resolvedDesc, nullptr, m_sceneColor.GetAddressOf()),
                  "CreateTexture2D sceneColor");
    ThrowIfFailed(
        m_device->CreateShaderResourceView(m_sceneColor.Get(), nullptr, m_sceneColorSrv.GetAddressOf()),
        "CreateSRV sceneColor");

    D3D11_TEXTURE2D_DESC depthDesc = {};
    depthDesc.Width = static_cast<UINT>(m_width);
    depthDesc.Height = static_cast<UINT>(m_height);
    depthDesc.MipLevels = 1;
    depthDesc.ArraySize = 1;
    depthDesc.Format = DXGI_FORMAT_R24G8_TYPELESS;
    depthDesc.SampleDesc.Count = m_sampleCount;
    depthDesc.Usage = D3D11_USAGE_DEFAULT;
    depthDesc.BindFlags = D3D11_BIND_DEPTH_STENCIL | D3D11_BIND_SHADER_RESOURCE;
    ComPtr<ID3D11Texture2D> depthTexture;
    ThrowIfFailed(m_device->CreateTexture2D(&depthDesc, nullptr, depthTexture.GetAddressOf()),
                  "CreateTexture2D depth");

    D3D11_DEPTH_STENCIL_VIEW_DESC dsvDesc = {};
    dsvDesc.Format = DXGI_FORMAT_D24_UNORM_S8_UINT;
    dsvDesc.ViewDimension = m_sampleCount > 1 ? D3D11_DSV_DIMENSION_TEXTURE2DMS
                                              : D3D11_DSV_DIMENSION_TEXTURE2D;
    ThrowIfFailed(
        m_device->CreateDepthStencilView(depthTexture.Get(), &dsvDesc, m_depthStencil.GetAddressOf()),
        "CreateDepthStencilView");

    if (m_sampleCount > 1) {
        D3D11_SHADER_RESOURCE_VIEW_DESC srvDesc = {};
        srvDesc.Format = DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
        srvDesc.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DMS;
        ThrowIfFailed(
            m_device->CreateShaderResourceView(depthTexture.Get(), &srvDesc, m_depthSrv.GetAddressOf()),
            "CreateSRV depth");
    }

    D3D11_DEPTH_STENCIL_VIEW_DESC roDsvDesc = dsvDesc;
    roDsvDesc.Flags = D3D11_DSV_READ_ONLY_DEPTH | D3D11_DSV_READ_ONLY_STENCIL;
    ThrowIfFailed(m_device->CreateDepthStencilView(depthTexture.Get(), &roDsvDesc,
                                                   m_depthReadOnlyDsv.GetAddressOf()),
                  "CreateDepthStencilView readonly");

    m_bloomWidth = (m_width + 1) / 2;
    m_bloomHeight = (m_height + 1) / 2;
    D3D11_TEXTURE2D_DESC bloomDesc = {};
    bloomDesc.Width = static_cast<UINT>(m_bloomWidth);
    bloomDesc.Height = static_cast<UINT>(m_bloomHeight);
    bloomDesc.MipLevels = 1;
    bloomDesc.ArraySize = 1;
    bloomDesc.Format = hdrFormat;
    bloomDesc.SampleDesc.Count = 1;
    bloomDesc.Usage = D3D11_USAGE_DEFAULT;
    bloomDesc.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
    for (int i = 0; i < 2; ++i) {
        ComPtr<ID3D11Texture2D> tex;
        ThrowIfFailed(m_device->CreateTexture2D(&bloomDesc, nullptr, tex.GetAddressOf()),
                      "CreateTexture2D bloom");
        ThrowIfFailed(
            m_device->CreateRenderTargetView(tex.Get(), nullptr, m_bloomRtv[i].GetAddressOf()),
            "CreateRTV bloom");
        ThrowIfFailed(
            m_device->CreateShaderResourceView(tex.Get(), nullptr, m_bloomSrv[i].GetAddressOf()),
            "CreateSRV bloom");
    }

    ComPtr<ID3D11Texture2D> godRaysTex;
    ThrowIfFailed(m_device->CreateTexture2D(&bloomDesc, nullptr, godRaysTex.GetAddressOf()),
                  "CreateTexture2D godrays");
    ThrowIfFailed(
        m_device->CreateRenderTargetView(godRaysTex.Get(), nullptr, m_godRaysRtv.GetAddressOf()),
        "CreateRTV godrays");
    ThrowIfFailed(
        m_device->CreateShaderResourceView(godRaysTex.Get(), nullptr, m_godRaysSrv.GetAddressOf()),
        "CreateSRV godrays");

    D3D11_TEXTURE2D_DESC aoDesc = bloomDesc;
    aoDesc.Format = DXGI_FORMAT_R8_UNORM;
    ComPtr<ID3D11Texture2D> ssaoTex;
    ThrowIfFailed(m_device->CreateTexture2D(&aoDesc, nullptr, ssaoTex.GetAddressOf()),
                  "CreateTexture2D ssao");
    ThrowIfFailed(m_device->CreateRenderTargetView(ssaoTex.Get(), nullptr, m_ssaoRtv.GetAddressOf()),
                  "CreateRTV ssao");
    ThrowIfFailed(
        m_device->CreateShaderResourceView(ssaoTex.Get(), nullptr, m_ssaoSrv.GetAddressOf()),
        "CreateSRV ssao");

    ComPtr<ID3D11Texture2D> ssaoBlurTex;
    ThrowIfFailed(m_device->CreateTexture2D(&aoDesc, nullptr, ssaoBlurTex.GetAddressOf()),
                  "CreateTexture2D ssaoBlur");
    ThrowIfFailed(
        m_device->CreateRenderTargetView(ssaoBlurTex.Get(), nullptr, m_ssaoBlurRtv.GetAddressOf()),
        "CreateRTV ssaoBlur");
    ThrowIfFailed(
        m_device->CreateShaderResourceView(ssaoBlurTex.Get(), nullptr, m_ssaoBlurSrv.GetAddressOf()),
        "CreateSRV ssaoBlur");

    m_reflectionWidth = m_width;
    m_reflectionHeight = m_height;
    D3D11_TEXTURE2D_DESC reflDesc = {};
    reflDesc.Width = static_cast<UINT>(m_reflectionWidth);
    reflDesc.Height = static_cast<UINT>(m_reflectionHeight);
    reflDesc.MipLevels = 1;
    reflDesc.ArraySize = 1;
    reflDesc.Format = hdrFormat;
    reflDesc.SampleDesc.Count = 1;
    reflDesc.Usage = D3D11_USAGE_DEFAULT;
    reflDesc.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
    ThrowIfFailed(m_device->CreateTexture2D(&reflDesc, nullptr, m_reflectionColor.GetAddressOf()),
                  "CreateTexture2D reflection");
    ThrowIfFailed(m_device->CreateRenderTargetView(m_reflectionColor.Get(), nullptr,
                                                   m_reflectionRtv.GetAddressOf()),
                  "CreateRTV reflection");
    ThrowIfFailed(m_device->CreateShaderResourceView(m_reflectionColor.Get(), nullptr,
                                                     m_reflectionSrv.GetAddressOf()),
                  "CreateSRV reflection");

    D3D11_TEXTURE2D_DESC reflDepthDesc = {};
    reflDepthDesc.Width = static_cast<UINT>(m_reflectionWidth);
    reflDepthDesc.Height = static_cast<UINT>(m_reflectionHeight);
    reflDepthDesc.MipLevels = 1;
    reflDepthDesc.ArraySize = 1;
    reflDepthDesc.Format = DXGI_FORMAT_D24_UNORM_S8_UINT;
    reflDepthDesc.SampleDesc.Count = 1;
    reflDepthDesc.Usage = D3D11_USAGE_DEFAULT;
    reflDepthDesc.BindFlags = D3D11_BIND_DEPTH_STENCIL;
    ComPtr<ID3D11Texture2D> reflDepthTex;
    ThrowIfFailed(m_device->CreateTexture2D(&reflDepthDesc, nullptr, reflDepthTex.GetAddressOf()),
                  "CreateTexture2D reflection depth");
    ThrowIfFailed(m_device->CreateDepthStencilView(reflDepthTex.Get(), nullptr,
                                                   m_reflectionDsv.GetAddressOf()),
                  "CreateDSV reflection");
}

void Dx11Renderer::ReleaseOffscreenTargets() {
    m_context->OMSetRenderTargets(0, nullptr, nullptr);
    m_sceneColorRtv.Reset();
    m_sceneColorMs.Reset();
    m_sceneColorSrv.Reset();
    m_sceneColor.Reset();
    m_depthStencil.Reset();
    m_depthSrv.Reset();
    for (int i = 0; i < 2; ++i) {
        m_bloomRtv[i].Reset();
        m_bloomSrv[i].Reset();
    }
    m_godRaysRtv.Reset();
    m_godRaysSrv.Reset();
    m_ssaoRtv.Reset();
    m_ssaoSrv.Reset();
    m_ssaoBlurRtv.Reset();
    m_ssaoBlurSrv.Reset();
    m_depthReadOnlyDsv.Reset();
    m_reflectionColor.Reset();
    m_reflectionRtv.Reset();
    m_reflectionSrv.Reset();
    m_reflectionDsv.Reset();
}

void Dx11Renderer::CreatePipeline() {
    ComPtr<ID3DBlob> vsBlob = CompileShader(kModelShader, "VSMain", "vs_5_0");
    ComPtr<ID3DBlob> psBlob = CompileShader(kModelShader, "PSMain", "ps_5_0");

    ThrowIfFailed(
        m_device->CreateVertexShader(vsBlob->GetBufferPointer(), vsBlob->GetBufferSize(), nullptr,
                                     m_vertexShader.GetAddressOf()),
        "CreateVertexShader");
    ThrowIfFailed(
        m_device->CreatePixelShader(psBlob->GetBufferPointer(), psBlob->GetBufferSize(), nullptr,
                                    m_pixelShader.GetAddressOf()),
        "CreatePixelShader");

    const D3D11_INPUT_ELEMENT_DESC layout[] = {
        { "POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 0, D3D11_INPUT_PER_VERTEX_DATA, 0 },
        { "NORMAL", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 12, D3D11_INPUT_PER_VERTEX_DATA, 0 },
        { "TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 24, D3D11_INPUT_PER_VERTEX_DATA, 0 },
        { "TEXCOORD", 1, DXGI_FORMAT_R32G32B32A32_FLOAT, 1, 0, D3D11_INPUT_PER_INSTANCE_DATA, 1 },
        { "TEXCOORD", 2, DXGI_FORMAT_R32G32B32A32_FLOAT, 1, 16, D3D11_INPUT_PER_INSTANCE_DATA, 1 },
        { "TEXCOORD", 3, DXGI_FORMAT_R32G32B32A32_FLOAT, 1, 32, D3D11_INPUT_PER_INSTANCE_DATA, 1 },
        { "TEXCOORD", 4, DXGI_FORMAT_R32G32B32A32_FLOAT, 1, 48, D3D11_INPUT_PER_INSTANCE_DATA, 1 },
    };
    ThrowIfFailed(
        m_device->CreateInputLayout(layout, static_cast<UINT>(std::size(layout)),
                                    vsBlob->GetBufferPointer(), vsBlob->GetBufferSize(),
                                    m_inputLayout.GetAddressOf()),
        "CreateInputLayout");

    D3D11_BUFFER_DESC cbDesc = {};
    cbDesc.ByteWidth = sizeof(TransformConstants);
    cbDesc.Usage = D3D11_USAGE_DYNAMIC;
    cbDesc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    cbDesc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    ThrowIfFailed(m_device->CreateBuffer(&cbDesc, nullptr, m_constantBuffer.GetAddressOf()),
                  "CreateBuffer constant");

    D3D11_RASTERIZER_DESC rasterDesc = {};
    rasterDesc.FillMode = D3D11_FILL_SOLID;
    rasterDesc.CullMode = D3D11_CULL_NONE;
    rasterDesc.FrontCounterClockwise = FALSE;
    rasterDesc.DepthClipEnable = TRUE;
    rasterDesc.MultisampleEnable = TRUE;
    ThrowIfFailed(m_device->CreateRasterizerState(&rasterDesc, m_rasterizerState.GetAddressOf()),
                  "CreateRasterizerState");

    D3D11_DEPTH_STENCIL_DESC depthDesc = {};
    depthDesc.DepthEnable = TRUE;
    depthDesc.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL;
    depthDesc.DepthFunc = D3D11_COMPARISON_GREATER;
    ThrowIfFailed(m_device->CreateDepthStencilState(&depthDesc, m_depthState.GetAddressOf()),
                  "CreateDepthStencilState");

    D3D11_BLEND_DESC blendDesc = {};
    blendDesc.AlphaToCoverageEnable = TRUE;
    blendDesc.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
    ThrowIfFailed(m_device->CreateBlendState(&blendDesc, m_alphaToCoverageState.GetAddressOf()),
                  "CreateBlendState alpha-to-coverage");

    const uint32_t whitePixel = 0xFFAAAAAAu;
    D3D11_TEXTURE2D_DESC whiteDesc = {};
    whiteDesc.Width = 1;
    whiteDesc.Height = 1;
    whiteDesc.MipLevels = 1;
    whiteDesc.ArraySize = 1;
    whiteDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    whiteDesc.SampleDesc.Count = 1;
    whiteDesc.Usage = D3D11_USAGE_IMMUTABLE;
    whiteDesc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    D3D11_SUBRESOURCE_DATA whiteData = {};
    whiteData.pSysMem = &whitePixel;
    whiteData.SysMemPitch = 4;
    ComPtr<ID3D11Texture2D> whiteTexture;
    ThrowIfFailed(m_device->CreateTexture2D(&whiteDesc, &whiteData, whiteTexture.GetAddressOf()),
                  "CreateTexture2D white");
    ThrowIfFailed(
        m_device->CreateShaderResourceView(whiteTexture.Get(), nullptr, m_whiteTexture.GetAddressOf()),
        "CreateShaderResourceView white");

    const uint32_t transparentPixel = 0x00000000u;
    whiteData.pSysMem = &transparentPixel;
    ComPtr<ID3D11Texture2D> transparentTexture;
    ThrowIfFailed(
        m_device->CreateTexture2D(&whiteDesc, &whiteData, transparentTexture.GetAddressOf()),
        "CreateTexture2D transparent");
    ThrowIfFailed(
        m_device->CreateShaderResourceView(transparentTexture.Get(), nullptr,
                                            m_transparentTexture.GetAddressOf()),
        "CreateShaderResourceView transparent");
}

void Dx11Renderer::CreateTerrainPipeline() {
    ComPtr<ID3DBlob> vsBlob = CompileShader(kTerrainShader, "VSMain", "vs_5_0");
    ComPtr<ID3DBlob> psBlob = CompileShader(kTerrainShader, "PSMain", "ps_5_0");

    ThrowIfFailed(
        m_device->CreateVertexShader(vsBlob->GetBufferPointer(), vsBlob->GetBufferSize(), nullptr,
                                     m_terrainVS.GetAddressOf()),
        "CreateVertexShader terrain");
    ThrowIfFailed(
        m_device->CreatePixelShader(psBlob->GetBufferPointer(), psBlob->GetBufferSize(), nullptr,
                                    m_terrainPS.GetAddressOf()),
        "CreatePixelShader terrain");

    const D3D11_INPUT_ELEMENT_DESC layout[] = {
        { "POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 0, D3D11_INPUT_PER_VERTEX_DATA, 0 },
        { "NORMAL", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 12, D3D11_INPUT_PER_VERTEX_DATA, 0 },
        { "TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 24, D3D11_INPUT_PER_VERTEX_DATA, 0 },
        { "TEXCOORD", 1, DXGI_FORMAT_R32_FLOAT, 0, 32, D3D11_INPUT_PER_VERTEX_DATA, 0 },
    };
    ThrowIfFailed(
        m_device->CreateInputLayout(layout, static_cast<UINT>(std::size(layout)),
                                    vsBlob->GetBufferPointer(), vsBlob->GetBufferSize(),
                                    m_terrainLayout.GetAddressOf()),
        "CreateInputLayout terrain");

    D3D11_BUFFER_DESC cbDesc = {};
    cbDesc.ByteWidth = sizeof(TerrainConstants);
    cbDesc.Usage = D3D11_USAGE_DYNAMIC;
    cbDesc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    cbDesc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    ThrowIfFailed(m_device->CreateBuffer(&cbDesc, nullptr, m_terrainConstantBuffer.GetAddressOf()),
                  "CreateBuffer terrain constant");

    D3D11_SAMPLER_DESC samplerDesc = {};
    samplerDesc.Filter = D3D11_FILTER_ANISOTROPIC;
    samplerDesc.MaxAnisotropy = 8;
    samplerDesc.AddressU = D3D11_TEXTURE_ADDRESS_WRAP;
    samplerDesc.AddressV = D3D11_TEXTURE_ADDRESS_WRAP;
    samplerDesc.AddressW = D3D11_TEXTURE_ADDRESS_WRAP;
    samplerDesc.MaxLOD = D3D11_FLOAT32_MAX;
    ThrowIfFailed(m_device->CreateSamplerState(&samplerDesc, m_sampler.GetAddressOf()),
                  "CreateSamplerState");

    samplerDesc.AddressU = D3D11_TEXTURE_ADDRESS_CLAMP;
    samplerDesc.AddressV = D3D11_TEXTURE_ADDRESS_CLAMP;
    samplerDesc.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
    ThrowIfFailed(m_device->CreateSamplerState(&samplerDesc, m_clampSampler.GetAddressOf()),
                  "CreateSamplerState clamp");
}

void Dx11Renderer::CreateSkyPipeline() {
    ComPtr<ID3DBlob> vsBlob = CompileShader(kSkyShader, "VSMain", "vs_5_0");
    ComPtr<ID3DBlob> psBlob = CompileShader(kSkyShader, "PSMain", "ps_5_0");

    ThrowIfFailed(
        m_device->CreateVertexShader(vsBlob->GetBufferPointer(), vsBlob->GetBufferSize(), nullptr,
                                     m_skyVS.GetAddressOf()),
        "CreateVertexShader sky");
    ThrowIfFailed(
        m_device->CreatePixelShader(psBlob->GetBufferPointer(), psBlob->GetBufferSize(), nullptr,
                                    m_skyPS.GetAddressOf()),
        "CreatePixelShader sky");

    D3D11_BUFFER_DESC cbDesc = {};
    cbDesc.ByteWidth = sizeof(SkyConstants);
    cbDesc.Usage = D3D11_USAGE_DYNAMIC;
    cbDesc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    cbDesc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    ThrowIfFailed(m_device->CreateBuffer(&cbDesc, nullptr, m_skyConstantBuffer.GetAddressOf()),
                  "CreateBuffer sky constant");

    D3D11_DEPTH_STENCIL_DESC depthDesc = {};
    depthDesc.DepthEnable = FALSE;
    depthDesc.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ZERO;
    depthDesc.DepthFunc = D3D11_COMPARISON_ALWAYS;
    ThrowIfFailed(m_device->CreateDepthStencilState(&depthDesc, m_skyDepthState.GetAddressOf()),
                  "CreateDepthStencilState sky");
}

void Dx11Renderer::CreateShadowResources() {
    const UINT size = 4096;
    D3D11_TEXTURE2D_DESC desc = {};
    desc.Width = size;
    desc.Height = size;
    desc.MipLevels = 1;
    desc.ArraySize = 1;
    desc.Format = DXGI_FORMAT_R24G8_TYPELESS;
    desc.SampleDesc.Count = 1;
    desc.Usage = D3D11_USAGE_DEFAULT;
    desc.BindFlags = D3D11_BIND_DEPTH_STENCIL | D3D11_BIND_SHADER_RESOURCE;
    ThrowIfFailed(m_device->CreateTexture2D(&desc, nullptr, m_shadowMap.GetAddressOf()),
                  "CreateTexture2D shadow");

    D3D11_DEPTH_STENCIL_VIEW_DESC dsvDesc = {};
    dsvDesc.Format = DXGI_FORMAT_D24_UNORM_S8_UINT;
    dsvDesc.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2D;
    ThrowIfFailed(m_device->CreateDepthStencilView(m_shadowMap.Get(), &dsvDesc,
                                                   m_shadowDsv.GetAddressOf()),
                  "CreateDSV shadow");

    D3D11_SHADER_RESOURCE_VIEW_DESC srvDesc = {};
    srvDesc.Format = DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
    srvDesc.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
    srvDesc.Texture2D.MipLevels = 1;
    ThrowIfFailed(m_device->CreateShaderResourceView(m_shadowMap.Get(), &srvDesc,
                                                     m_shadowSrv.GetAddressOf()),
                  "CreateSRV shadow");

    ComPtr<ID3DBlob> vsModel = CompileShader(kShadowShader, "VSModel", "vs_5_0");
    ThrowIfFailed(m_device->CreateVertexShader(vsModel->GetBufferPointer(), vsModel->GetBufferSize(),
                                               nullptr, m_modelShadowVS.GetAddressOf()),
                  "CreateVertexShader shadow model");
    ComPtr<ID3DBlob> psModel = CompileShader(kShadowShader, "PSModel", "ps_5_0");
    ThrowIfFailed(m_device->CreatePixelShader(psModel->GetBufferPointer(), psModel->GetBufferSize(),
                                              nullptr, m_modelShadowPS.GetAddressOf()),
                  "CreatePixelShader shadow model");
    ComPtr<ID3DBlob> vsTerrain = CompileShader(kShadowShader, "VSTerrain", "vs_5_0");
    ThrowIfFailed(m_device->CreateVertexShader(vsTerrain->GetBufferPointer(),
                                               vsTerrain->GetBufferSize(), nullptr,
                                               m_terrainShadowVS.GetAddressOf()),
                  "CreateVertexShader shadow terrain");

    D3D11_BUFFER_DESC cbDesc = {};
    cbDesc.ByteWidth = sizeof(ShadowConstants);
    cbDesc.Usage = D3D11_USAGE_DYNAMIC;
    cbDesc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    cbDesc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    ThrowIfFailed(m_device->CreateBuffer(&cbDesc, nullptr, m_shadowConstantBuffer.GetAddressOf()),
                  "CreateBuffer shadow constant");

    D3D11_SAMPLER_DESC sampDesc = {};
    sampDesc.Filter = D3D11_FILTER_COMPARISON_MIN_MAG_LINEAR_MIP_POINT;
    sampDesc.AddressU = D3D11_TEXTURE_ADDRESS_BORDER;
    sampDesc.AddressV = D3D11_TEXTURE_ADDRESS_BORDER;
    sampDesc.AddressW = D3D11_TEXTURE_ADDRESS_BORDER;
    sampDesc.BorderColor[0] = 1.0f;
    sampDesc.BorderColor[1] = 1.0f;
    sampDesc.BorderColor[2] = 1.0f;
    sampDesc.BorderColor[3] = 1.0f;
    sampDesc.ComparisonFunc = D3D11_COMPARISON_LESS_EQUAL;
    ThrowIfFailed(m_device->CreateSamplerState(&sampDesc, m_shadowSampler.GetAddressOf()),
                  "CreateSamplerState shadow");

    D3D11_RASTERIZER_DESC rastDesc = {};
    rastDesc.FillMode = D3D11_FILL_SOLID;
    rastDesc.CullMode = D3D11_CULL_FRONT;
    rastDesc.DepthClipEnable = TRUE;
    rastDesc.DepthBias = 150;
    rastDesc.SlopeScaledDepthBias = 2.0f;
    ThrowIfFailed(m_device->CreateRasterizerState(&rastDesc, m_shadowRasterizer.GetAddressOf()),
                  "CreateRasterizerState shadow");

    D3D11_DEPTH_STENCIL_DESC shadowDepthDesc = {};
    shadowDepthDesc.DepthEnable = TRUE;
    shadowDepthDesc.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ALL;
    shadowDepthDesc.DepthFunc = D3D11_COMPARISON_LESS;
    ThrowIfFailed(
        m_device->CreateDepthStencilState(&shadowDepthDesc, m_shadowDepthState.GetAddressOf()),
        "CreateDepthStencilState shadow");
}

void Dx11Renderer::BeginShadowPass(const glm::vec3& sunDirection, const glm::vec3& center,
                                   float radius) {
    glm::vec3 lightDir = glm::normalize(sunDirection);
    if (lightDir.y < 0.1f) {
        lightDir.y = 0.1f;
        lightDir = glm::normalize(lightDir);
    }
    const glm::vec3 eye = center + lightDir * (radius * 2.0f);
    const glm::vec3 up = glm::abs(lightDir.y) > 0.99f ? glm::vec3(0.0f, 0.0f, 1.0f)
                                                      : glm::vec3(0.0f, 1.0f, 0.0f);
    const glm::mat4 view = glm::lookAtLH(eye, center, up);
    const glm::mat4 proj = glm::orthoLH_ZO(-radius, radius, -radius, radius, 0.1f, radius * 4.0f);
    m_lightViewProj = proj * view;

    ShadowConstants sc;
    sc.lightViewProj = m_lightViewProj;
    D3D11_MAPPED_SUBRESOURCE mapped = {};
    if (SUCCEEDED(
            m_context->Map(m_shadowConstantBuffer.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
        std::memcpy(mapped.pData, &sc, sizeof(sc));
        m_context->Unmap(m_shadowConstantBuffer.Get(), 0);
    }

    ID3D11ShaderResourceView* nulls[18] = {};
    m_context->PSSetShaderResources(0, 18, nulls);

    m_context->OMSetRenderTargets(0, nullptr, m_shadowDsv.Get());
    m_context->ClearDepthStencilView(m_shadowDsv.Get(), D3D11_CLEAR_DEPTH, 1.0f, 0);
    m_context->OMSetDepthStencilState(m_shadowDepthState.Get(), 0);
    m_context->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFFu);
    m_context->RSSetState(m_shadowRasterizer.Get());

    D3D11_VIEWPORT viewport = {};
    viewport.Width = 4096.0f;
    viewport.Height = 4096.0f;
    viewport.MaxDepth = 1.0f;
    m_context->RSSetViewports(1, &viewport);
    m_context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

    m_shadowPass = true;
}

void Dx11Renderer::EndShadowPass() {
    m_shadowPass = false;
    m_shadowMapValid = true;

    m_context->OMSetRenderTargets(1, m_sceneColorRtv.GetAddressOf(), m_depthStencil.Get());
    m_context->RSSetState(m_rasterizerState.Get());
    D3D11_VIEWPORT viewport = {};
    viewport.Width = static_cast<float>(m_width);
    viewport.Height = static_cast<float>(m_height);
    viewport.MaxDepth = 1.0f;
    m_context->RSSetViewports(1, &viewport);

    UpdateModelConstants();
}

void Dx11Renderer::CreateWaterPipeline() {
    ComPtr<ID3DBlob> vsBlob = CompileShader(kWaterShader, "VSMain", "vs_5_0");
    ComPtr<ID3DBlob> psBlob = CompileShader(kWaterShader, "PSMain", "ps_5_0");
    ThrowIfFailed(m_device->CreateVertexShader(vsBlob->GetBufferPointer(), vsBlob->GetBufferSize(),
                                               nullptr, m_waterVS.GetAddressOf()),
                  "CreateVertexShader water");
    ThrowIfFailed(m_device->CreatePixelShader(psBlob->GetBufferPointer(), psBlob->GetBufferSize(),
                                              nullptr, m_waterPS.GetAddressOf()),
                  "CreatePixelShader water");

    const D3D11_INPUT_ELEMENT_DESC layout[] = {
        { "POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 0, D3D11_INPUT_PER_VERTEX_DATA, 0 },
        { "NORMAL", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 12, D3D11_INPUT_PER_VERTEX_DATA, 0 },
        { "TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 24, D3D11_INPUT_PER_VERTEX_DATA, 0 },
    };
    ThrowIfFailed(m_device->CreateInputLayout(layout, static_cast<UINT>(std::size(layout)),
                                              vsBlob->GetBufferPointer(), vsBlob->GetBufferSize(),
                                              m_waterLayout.GetAddressOf()),
                  "CreateInputLayout water");

    D3D11_BUFFER_DESC cbDesc = {};
    cbDesc.ByteWidth = sizeof(WaterConstants);
    cbDesc.Usage = D3D11_USAGE_DYNAMIC;
    cbDesc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    cbDesc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    ThrowIfFailed(m_device->CreateBuffer(&cbDesc, nullptr, m_waterConstantBuffer.GetAddressOf()),
                  "CreateBuffer water constant");

    D3D11_BLEND_DESC blendDesc = {};
    blendDesc.RenderTarget[0].BlendEnable = FALSE;
    blendDesc.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
    ThrowIfFailed(m_device->CreateBlendState(&blendDesc, m_waterBlendState.GetAddressOf()),
                  "CreateBlendState water");

    D3D11_DEPTH_STENCIL_DESC depthDesc = {};
    depthDesc.DepthEnable = TRUE;
    depthDesc.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ZERO;
    depthDesc.DepthFunc = D3D11_COMPARISON_GREATER;
    ThrowIfFailed(m_device->CreateDepthStencilState(&depthDesc, m_waterDepthState.GetAddressOf()),
                  "CreateDepthStencilState water");
}

void Dx11Renderer::BeginReflectionPass(float waterHeight) {
    m_savedView = m_view;
    m_savedProjection = m_projection;
    m_savedCameraPos = m_cameraPos;
    m_reflectionPass = true;
    m_reflectionWaterHeight = waterHeight;

    glm::mat4 reflect(1.0f);
    reflect[1][1] = -1.0f;
    reflect[3][1] = 2.0f * waterHeight;
    m_view = m_savedView * reflect;
    m_cameraPos = glm::vec3(m_savedCameraPos.x, 2.0f * waterHeight - m_savedCameraPos.y,
                            m_savedCameraPos.z);

    const float clear[4] = { m_environment.fogColor.r, m_environment.fogColor.g,
                             m_environment.fogColor.b, 1.0f };
    m_context->OMSetRenderTargets(1, m_reflectionRtv.GetAddressOf(), m_reflectionDsv.Get());
    m_context->ClearRenderTargetView(m_reflectionRtv.Get(), clear);
    m_context->ClearDepthStencilView(m_reflectionDsv.Get(),
                                     D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, 0.0f, 0);
    m_context->OMSetDepthStencilState(m_depthState.Get(), 0);
    m_context->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFFu);
    m_context->RSSetState(m_rasterizerState.Get());

    D3D11_VIEWPORT viewport = {};
    viewport.Width = static_cast<float>(m_reflectionWidth);
    viewport.Height = static_cast<float>(m_reflectionHeight);
    viewport.MaxDepth = 1.0f;
    m_context->RSSetViewports(1, &viewport);

    UpdateModelConstants();
}

void Dx11Renderer::EndReflectionPass() {
    m_view = m_savedView;
    m_projection = m_savedProjection;
    m_cameraPos = m_savedCameraPos;
    m_reflectionPass = false;

    m_context->OMSetRenderTargets(1, m_sceneColorRtv.GetAddressOf(), m_depthStencil.Get());
    m_context->RSSetState(m_rasterizerState.Get());

    D3D11_VIEWPORT viewport = {};
    viewport.Width = static_cast<float>(m_width);
    viewport.Height = static_cast<float>(m_height);
    viewport.MaxDepth = 1.0f;
    m_context->RSSetViewports(1, &viewport);

    UpdateModelConstants();
}

void Dx11Renderer::DrawWater(const WaterParams& water) {
    if (water.mesh == kInvalidMesh || water.mesh >= m_meshes.size()) {
        return;
    }
    const GpuMesh& gpu = m_meshes[water.mesh];

    WaterConstants constants;
    constants.viewProj = m_projection * m_view;
    constants.invProj = glm::inverse(m_projection);
    constants.view = m_view;
    constants.cameraPos = glm::vec4(m_cameraPos, 1.0f);
    constants.sunDir = glm::vec4(glm::normalize(m_environment.sunDirection),
                                 m_environment.sunIntensity);
    constants.sunColor = glm::vec4(m_environment.sunColor, 1.0f);
    constants.shallowColor = glm::vec4(water.shallowColor, water.waveStrength);
    constants.deepColor = glm::vec4(water.deepColor, water.waveScale);
    constants.params = glm::vec4(water.time, water.foamDepth, water.transparencyDepth, water.height);
    constants.screen =
        glm::vec4(static_cast<float>(m_width), static_cast<float>(m_height),
                  water.reflective ? 1.0f : 0.0f, m_environment.fogEnabled ? 1.0f : 0.0f);
    constants.fogColor = glm::vec4(m_environment.fogColor, 1.0f);

    D3D11_MAPPED_SUBRESOURCE mapped = {};
    if (SUCCEEDED(m_context->Map(m_waterConstantBuffer.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
        std::memcpy(mapped.pData, &constants, sizeof(constants));
        m_context->Unmap(m_waterConstantBuffer.Get(), 0);
    }

    m_context->OMSetRenderTargets(1, m_sceneColorRtv.GetAddressOf(), m_depthReadOnlyDsv.Get());
    m_context->OMSetDepthStencilState(m_waterDepthState.Get(), 0);
    m_context->OMSetBlendState(m_waterBlendState.Get(), nullptr, 0xFFFFFFFFu);
    m_context->RSSetState(m_rasterizerState.Get());

    m_context->IASetInputLayout(m_waterLayout.Get());
    const UINT stride = sizeof(ModelVertex);
    const UINT offset = 0;
    m_context->IASetVertexBuffers(0, 1, gpu.vertexBuffer.GetAddressOf(), &stride, &offset);
    m_context->IASetIndexBuffer(gpu.indexBuffer.Get(), DXGI_FORMAT_R32_UINT, 0);
    m_context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    m_context->VSSetShader(m_waterVS.Get(), nullptr, 0);
    m_context->PSSetShader(m_waterPS.Get(), nullptr, 0);
    m_context->VSSetConstantBuffers(0, 1, m_waterConstantBuffer.GetAddressOf());
    m_context->PSSetConstantBuffers(0, 1, m_waterConstantBuffer.GetAddressOf());
    ID3D11ShaderResourceView* srvs[2] = { m_reflectionSrv.Get(), m_depthSrv.Get() };
    m_context->PSSetShaderResources(0, 2, srvs);
    m_context->PSSetSamplers(0, 1, m_clampSampler.GetAddressOf());
    m_context->DrawIndexed(gpu.indexCount, 0, 0);

    ID3D11ShaderResourceView* nulls[2] = { nullptr, nullptr };
    m_context->PSSetShaderResources(0, 2, nulls);
    m_context->OMSetRenderTargets(1, m_sceneColorRtv.GetAddressOf(), m_depthStencil.Get());
    m_context->OMSetDepthStencilState(m_depthState.Get(), 0);
    m_context->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFFu);
}

void Dx11Renderer::CreateParticlePipeline() {
    ComPtr<ID3DBlob> vsBlob = CompileShader(kParticleShader, "VSMain", "vs_5_0");
    ComPtr<ID3DBlob> psBlob = CompileShader(kParticleShader, "PSMain", "ps_5_0");
    ThrowIfFailed(m_device->CreateVertexShader(vsBlob->GetBufferPointer(), vsBlob->GetBufferSize(),
                                               nullptr, m_particleVS.GetAddressOf()),
                  "CreateVertexShader particle");
    ThrowIfFailed(m_device->CreatePixelShader(psBlob->GetBufferPointer(), psBlob->GetBufferSize(),
                                              nullptr, m_particlePS.GetAddressOf()),
                  "CreatePixelShader particle");

    const D3D11_INPUT_ELEMENT_DESC layout[] = {
        { "POSITION", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 0, D3D11_INPUT_PER_VERTEX_DATA, 0 },
        { "TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 8, D3D11_INPUT_PER_VERTEX_DATA, 0 },
        { "TEXCOORD", 1, DXGI_FORMAT_R32G32B32A32_FLOAT, 1, 0, D3D11_INPUT_PER_INSTANCE_DATA, 1 },
        { "TEXCOORD", 2, DXGI_FORMAT_R32G32B32A32_FLOAT, 1, 16, D3D11_INPUT_PER_INSTANCE_DATA, 1 },
        { "TEXCOORD", 3, DXGI_FORMAT_R32G32B32A32_FLOAT, 1, 32, D3D11_INPUT_PER_INSTANCE_DATA, 1 },
    };
    ThrowIfFailed(m_device->CreateInputLayout(layout, static_cast<UINT>(std::size(layout)),
                                              vsBlob->GetBufferPointer(), vsBlob->GetBufferSize(),
                                              m_particleLayout.GetAddressOf()),
                  "CreateInputLayout particle");

    const ParticleQuadVertex quad[4] = {
        { { -0.5f, -0.5f }, { 0.0f, 1.0f } },
        { { 0.5f, -0.5f }, { 1.0f, 1.0f } },
        { { 0.5f, 0.5f }, { 1.0f, 0.0f } },
        { { -0.5f, 0.5f }, { 0.0f, 0.0f } },
    };
    const uint32_t quadIndices[6] = { 0, 1, 2, 0, 2, 3 };

    D3D11_BUFFER_DESC vbDesc = {};
    vbDesc.ByteWidth = sizeof(quad);
    vbDesc.Usage = D3D11_USAGE_IMMUTABLE;
    vbDesc.BindFlags = D3D11_BIND_VERTEX_BUFFER;
    D3D11_SUBRESOURCE_DATA vbData = {};
    vbData.pSysMem = quad;
    ThrowIfFailed(m_device->CreateBuffer(&vbDesc, &vbData, m_particleQuadVB.GetAddressOf()),
                  "CreateBuffer particle quad vb");

    D3D11_BUFFER_DESC ibDesc = {};
    ibDesc.ByteWidth = sizeof(quadIndices);
    ibDesc.Usage = D3D11_USAGE_IMMUTABLE;
    ibDesc.BindFlags = D3D11_BIND_INDEX_BUFFER;
    D3D11_SUBRESOURCE_DATA ibData = {};
    ibData.pSysMem = quadIndices;
    ThrowIfFailed(m_device->CreateBuffer(&ibDesc, &ibData, m_particleQuadIB.GetAddressOf()),
                  "CreateBuffer particle quad ib");

    D3D11_BUFFER_DESC cbDesc = {};
    cbDesc.ByteWidth = sizeof(ParticleConstants);
    cbDesc.Usage = D3D11_USAGE_DYNAMIC;
    cbDesc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    cbDesc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    ThrowIfFailed(m_device->CreateBuffer(&cbDesc, nullptr, m_particleConstantBuffer.GetAddressOf()),
                  "CreateBuffer particle constant");

    D3D11_BLEND_DESC alphaDesc = {};
    alphaDesc.RenderTarget[0].BlendEnable = TRUE;
    alphaDesc.RenderTarget[0].SrcBlend = D3D11_BLEND_SRC_ALPHA;
    alphaDesc.RenderTarget[0].DestBlend = D3D11_BLEND_INV_SRC_ALPHA;
    alphaDesc.RenderTarget[0].BlendOp = D3D11_BLEND_OP_ADD;
    alphaDesc.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ONE;
    alphaDesc.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_INV_SRC_ALPHA;
    alphaDesc.RenderTarget[0].BlendOpAlpha = D3D11_BLEND_OP_ADD;
    alphaDesc.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
    ThrowIfFailed(m_device->CreateBlendState(&alphaDesc, m_particleAlphaBlend.GetAddressOf()),
                  "CreateBlendState particle alpha");

    D3D11_BLEND_DESC addDesc = alphaDesc;
    addDesc.RenderTarget[0].SrcBlend = D3D11_BLEND_ONE;
    addDesc.RenderTarget[0].DestBlend = D3D11_BLEND_ONE;
    addDesc.RenderTarget[0].SrcBlendAlpha = D3D11_BLEND_ONE;
    addDesc.RenderTarget[0].DestBlendAlpha = D3D11_BLEND_ONE;
    ThrowIfFailed(m_device->CreateBlendState(&addDesc, m_particleAdditiveBlend.GetAddressOf()),
                  "CreateBlendState particle additive");

    D3D11_DEPTH_STENCIL_DESC depthDesc = {};
    depthDesc.DepthEnable = TRUE;
    depthDesc.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ZERO;
    depthDesc.DepthFunc = D3D11_COMPARISON_GREATER;
    ThrowIfFailed(m_device->CreateDepthStencilState(&depthDesc, m_particleDepthState.GetAddressOf()),
                  "CreateDepthStencilState particle");
}

void Dx11Renderer::DrawParticles(const std::vector<ParticleInstance>& particles,
                                 TextureHandle texture, bool additive) {
    if (particles.empty()) {
        return;
    }

    const UINT count = static_cast<UINT>(particles.size());
    if (count > m_particleCapacity || !m_particleInstanceBuffer) {
        m_particleCapacity = count + count / 2 + 64;
        D3D11_BUFFER_DESC desc = {};
        desc.ByteWidth = m_particleCapacity * static_cast<UINT>(sizeof(ParticleInstance));
        desc.Usage = D3D11_USAGE_DYNAMIC;
        desc.BindFlags = D3D11_BIND_VERTEX_BUFFER;
        desc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
        m_particleInstanceBuffer.Reset();
        ThrowIfFailed(m_device->CreateBuffer(&desc, nullptr, m_particleInstanceBuffer.GetAddressOf()),
                      "CreateBuffer particle instances");
    }

    D3D11_MAPPED_SUBRESOURCE mapped = {};
    if (SUCCEEDED(m_context->Map(m_particleInstanceBuffer.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0,
                                 &mapped))) {
        std::memcpy(mapped.pData, particles.data(), count * sizeof(ParticleInstance));
        m_context->Unmap(m_particleInstanceBuffer.Get(), 0);
    }

    ParticleConstants constants;
    constants.viewProj = m_projection * m_view;
    constants.camRight = glm::vec4(m_view[0][0], m_view[1][0], m_view[2][0], 0.0f);
    constants.camUp = glm::vec4(m_view[0][1], m_view[1][1], m_view[2][1], 0.0f);
    using Clock = std::chrono::steady_clock;
    static const Clock::time_point startTime = Clock::now();
    const float timeSeconds =
        std::chrono::duration<float>(Clock::now() - startTime).count();
    constants.params = glm::vec4(additive ? 1.0f : 0.0f, timeSeconds * 0.75f, 0.0f, 0.0f);
    if (SUCCEEDED(m_context->Map(m_particleConstantBuffer.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0,
                                 &mapped))) {
        std::memcpy(mapped.pData, &constants, sizeof(constants));
        m_context->Unmap(m_particleConstantBuffer.Get(), 0);
    }

    m_context->OMSetDepthStencilState(m_particleDepthState.Get(), 0);
    m_context->OMSetBlendState(additive ? m_particleAdditiveBlend.Get() : m_particleAlphaBlend.Get(),
                               nullptr, 0xFFFFFFFFu);
    m_context->RSSetState(m_rasterizerState.Get());

    ID3D11Buffer* vbs[2] = { m_particleQuadVB.Get(), m_particleInstanceBuffer.Get() };
    const UINT strides[2] = { static_cast<UINT>(sizeof(ParticleQuadVertex)),
                              static_cast<UINT>(sizeof(ParticleInstance)) };
    const UINT offsets[2] = { 0, 0 };
    m_context->IASetInputLayout(m_particleLayout.Get());
    m_context->IASetVertexBuffers(0, 2, vbs, strides, offsets);
    m_context->IASetIndexBuffer(m_particleQuadIB.Get(), DXGI_FORMAT_R32_UINT, 0);
    m_context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    m_context->VSSetShader(m_particleVS.Get(), nullptr, 0);
    m_context->PSSetShader(m_particlePS.Get(), nullptr, 0);
    m_context->VSSetConstantBuffers(0, 1, m_particleConstantBuffer.GetAddressOf());
    ID3D11ShaderResourceView* tex = SrvFor(texture).Get();
    m_context->PSSetShaderResources(0, 1, &tex);
    m_context->PSSetSamplers(0, 1, m_sampler.GetAddressOf());
    m_context->DrawIndexedInstanced(6, count, 0, 0, 0);

    m_context->OMSetDepthStencilState(m_depthState.Get(), 0);
    m_context->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFFu);
}

void Dx11Renderer::CreateEffectPipeline() {
    ComPtr<ID3DBlob> vsBlob = CompileShader(kEffectMeshShader, "VSMain", "vs_5_0");
    ComPtr<ID3DBlob> psBlob = CompileShader(kEffectMeshShader, "PSMain", "ps_5_0");
    ThrowIfFailed(m_device->CreateVertexShader(vsBlob->GetBufferPointer(), vsBlob->GetBufferSize(),
                                               nullptr, m_effectVS.GetAddressOf()),
                  "CreateVertexShader effect mesh");
    ThrowIfFailed(m_device->CreatePixelShader(psBlob->GetBufferPointer(), psBlob->GetBufferSize(),
                                              nullptr, m_effectPS.GetAddressOf()),
                  "CreatePixelShader effect mesh");

    const D3D11_INPUT_ELEMENT_DESC layout[] = {
        { "POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 0, D3D11_INPUT_PER_VERTEX_DATA, 0 },
        { "NORMAL", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 12, D3D11_INPUT_PER_VERTEX_DATA, 0 },
        { "TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 24, D3D11_INPUT_PER_VERTEX_DATA, 0 },
    };
    ThrowIfFailed(m_device->CreateInputLayout(layout, static_cast<UINT>(std::size(layout)),
                                              vsBlob->GetBufferPointer(), vsBlob->GetBufferSize(),
                                              m_effectLayout.GetAddressOf()),
                  "CreateInputLayout effect mesh");

    D3D11_BUFFER_DESC cbDesc = {};
    cbDesc.ByteWidth = sizeof(EffectConstants);
    cbDesc.Usage = D3D11_USAGE_DYNAMIC;
    cbDesc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    cbDesc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    ThrowIfFailed(m_device->CreateBuffer(&cbDesc, nullptr, m_effectConstantBuffer.GetAddressOf()),
                  "CreateBuffer effect mesh constant");
}

void Dx11Renderer::DrawEffectMesh(MeshHandle mesh, TextureHandle texture, const glm::mat4& world,
                                  const glm::vec4& color, float time, bool additive) {
    if (mesh == kInvalidMesh || mesh >= m_meshes.size()) {
        return;
    }
    const GpuMesh& gpu = m_meshes[mesh];

    EffectConstants constants;
    constants.viewProj = m_projection * m_view;
    constants.world = world;
    constants.color = color;
    constants.params = glm::vec4(time * 0.55f, additive ? 1.8f : 1.0f, 0.0f, 0.0f);
    D3D11_MAPPED_SUBRESOURCE mapped = {};
    if (SUCCEEDED(m_context->Map(m_effectConstantBuffer.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0,
                                 &mapped))) {
        std::memcpy(mapped.pData, &constants, sizeof(constants));
        m_context->Unmap(m_effectConstantBuffer.Get(), 0);
    }

    const UINT stride = gpu.stride;
    const UINT offset = 0;
    ID3D11Buffer* vb = gpu.vertexBuffer.Get();
    m_context->IASetInputLayout(m_effectLayout.Get());
    m_context->IASetVertexBuffers(0, 1, &vb, &stride, &offset);
    m_context->IASetIndexBuffer(gpu.indexBuffer.Get(), DXGI_FORMAT_R32_UINT, 0);
    m_context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    m_context->VSSetShader(m_effectVS.Get(), nullptr, 0);
    m_context->PSSetShader(m_effectPS.Get(), nullptr, 0);
    m_context->VSSetConstantBuffers(0, 1, m_effectConstantBuffer.GetAddressOf());
    m_context->PSSetConstantBuffers(0, 1, m_effectConstantBuffer.GetAddressOf());
    ID3D11ShaderResourceView* srv = SrvFor(texture).Get();
    m_context->PSSetShaderResources(0, 1, &srv);
    m_context->PSSetSamplers(0, 1, m_sampler.GetAddressOf());
    m_context->OMSetDepthStencilState(m_particleDepthState.Get(), 0);
    m_context->OMSetBlendState(additive ? m_particleAdditiveBlend.Get() : m_particleAlphaBlend.Get(),
                               nullptr, 0xFFFFFFFFu);
    m_context->DrawIndexed(gpu.indexCount, 0, 0);
    m_context->OMSetDepthStencilState(m_depthState.Get(), 0);
    m_context->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFFu);
}

void Dx11Renderer::CreatePostPipeline() {
    ComPtr<ID3DBlob> vsBlob = CompileShader(kPostShader, "VSMain", "vs_5_0");
    ThrowIfFailed(m_device->CreateVertexShader(vsBlob->GetBufferPointer(), vsBlob->GetBufferSize(),
                                               nullptr, m_postVS.GetAddressOf()),
                  "CreateVertexShader post");

    ComPtr<ID3DBlob> brightBlob = CompileShader(kPostShader, "PSBright", "ps_5_0");
    ThrowIfFailed(m_device->CreatePixelShader(brightBlob->GetBufferPointer(),
                                              brightBlob->GetBufferSize(), nullptr,
                                              m_brightPS.GetAddressOf()),
                  "CreatePixelShader bright");

    ComPtr<ID3DBlob> blurBlob = CompileShader(kPostShader, "PSBlur", "ps_5_0");
    ThrowIfFailed(m_device->CreatePixelShader(blurBlob->GetBufferPointer(), blurBlob->GetBufferSize(),
                                              nullptr, m_blurPS.GetAddressOf()),
                  "CreatePixelShader blur");

    ComPtr<ID3DBlob> godRaysBlob = CompileShader(kPostShader, "PSGodRays", "ps_5_0");
    ThrowIfFailed(m_device->CreatePixelShader(godRaysBlob->GetBufferPointer(),
                                              godRaysBlob->GetBufferSize(), nullptr,
                                              m_godRaysPS.GetAddressOf()),
                  "CreatePixelShader godrays");

    ComPtr<ID3DBlob> ssaoBlob = CompileShader(kPostShader, "PSSsao", "ps_5_0");
    ThrowIfFailed(m_device->CreatePixelShader(ssaoBlob->GetBufferPointer(), ssaoBlob->GetBufferSize(),
                                              nullptr, m_ssaoPS.GetAddressOf()),
                  "CreatePixelShader ssao");

    ComPtr<ID3DBlob> ssaoBlurBlob = CompileShader(kPostShader, "PSSsaoBlur", "ps_5_0");
    ThrowIfFailed(m_device->CreatePixelShader(ssaoBlurBlob->GetBufferPointer(),
                                              ssaoBlurBlob->GetBufferSize(), nullptr,
                                              m_ssaoBlurPS.GetAddressOf()),
                  "CreatePixelShader ssaoBlur");

    ComPtr<ID3DBlob> compBlob = CompileShader(kPostShader, "PSComposite", "ps_5_0");
    ThrowIfFailed(m_device->CreatePixelShader(compBlob->GetBufferPointer(), compBlob->GetBufferSize(),
                                              nullptr, m_compositePS.GetAddressOf()),
                  "CreatePixelShader composite");

    ComPtr<ID3DBlob> compSimpleBlob = CompileShader(kPostShader, "PSComposeSimple", "ps_5_0");
    ThrowIfFailed(m_device->CreatePixelShader(compSimpleBlob->GetBufferPointer(),
                                              compSimpleBlob->GetBufferSize(), nullptr,
                                              m_composeSimplePS.GetAddressOf()),
                  "CreatePixelShader composeSimple");

    D3D11_BUFFER_DESC cbDesc = {};
    cbDesc.ByteWidth = sizeof(PostConstants);
    cbDesc.Usage = D3D11_USAGE_DYNAMIC;
    cbDesc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    cbDesc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    ThrowIfFailed(m_device->CreateBuffer(&cbDesc, nullptr, m_postConstantBuffer.GetAddressOf()),
                  "CreateBuffer post constant");
}

void Dx11Renderer::RunPostProcess() {
    if (m_sampleCount > 1) {
        m_context->ResolveSubresource(m_sceneColor.Get(), 0, m_sceneColorMs.Get(), 0,
                                      DXGI_FORMAT_R16G16B16A16_FLOAT);
    } else {
        m_context->CopyResource(m_sceneColor.Get(), m_sceneColorMs.Get());
    }

    ID3D11ShaderResourceView* nullSrv[6] = { nullptr, nullptr, nullptr,
                                             nullptr, nullptr, nullptr };
    m_context->OMSetDepthStencilState(m_skyDepthState.Get(), 0);
    m_context->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFFu);
    m_context->IASetInputLayout(nullptr);
    ID3D11Buffer* noBuffer = nullptr;
    const UINT zero = 0;
    m_context->IASetVertexBuffers(0, 1, &noBuffer, &zero, &zero);
    m_context->IASetIndexBuffer(nullptr, DXGI_FORMAT_R32_UINT, 0);
    m_context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    m_context->VSSetShader(m_postVS.Get(), nullptr, 0);
    m_context->PSSetSamplers(0, 1, m_clampSampler.GetAddressOf());

    const glm::vec3 sunDir = glm::normalize(m_environment.sunDirection);
    const glm::vec4 sunClip = (m_projection * m_view) * glm::vec4(m_cameraPos + sunDir * 1.0e6f, 1.0f);
    glm::vec2 sunUv(0.5f, 0.5f);
    float sunVisible = 0.0f;
    if (sunClip.w > 0.0001f) {
        const glm::vec2 ndc = glm::vec2(sunClip.x, sunClip.y) / sunClip.w;
        sunUv = glm::vec2(ndc.x * 0.5f + 0.5f, -ndc.y * 0.5f + 0.5f);
        const glm::vec2 outside = glm::max(glm::abs(ndc) - glm::vec2(1.0f), glm::vec2(0.0f));
        const float edgeFade = glm::clamp(1.0f - glm::max(outside.x, outside.y) * 2.0f, 0.0f, 1.0f);
        sunVisible = edgeFade * glm::clamp(m_environment.sunIntensity, 0.0f, 1.0f);
    }
    const float godRaysIntensity = 0.8f;

    const glm::mat4 invViewProj = glm::inverse(m_projection * m_view);
    const glm::mat4 invProj = glm::inverse(m_projection);
    const float scatterDensity = 0.85f;
    const float godRaysMaxDist = 1500.0f;
    const float godRaysStrength = std::max(m_environment.godRaysIntensity, 0.0f);
    const float lowSun = LowSunFactor(sunDir, m_environment.sunIntensity);
    const float ssaoRadius = 3.0f;
    const float ssaoBias = 0.12f;
    const float ssaoStrength = std::max(m_environment.ssaoIntensity, 0.0f);
    const float ssaoDebug = std::getenv("SHAIYA_AODEBUG") != nullptr ? -1.0f : 0.0f;

    auto setConstants = [&](float dirX, float dirY) {
        PostConstants pc;
        pc.texel = glm::vec4(1.0f / static_cast<float>(m_bloomWidth),
                             1.0f / static_cast<float>(m_bloomHeight), dirX, dirY);
        pc.tune = glm::vec4(glm::mix(1.2f, 1.03f, lowSun), glm::mix(0.9f, 1.12f, lowSun),
                            glm::mix(1.0f, 1.04f, lowSun), glm::mix(1.03f, 1.08f, lowSun));
        pc.grade = glm::vec4(glm::mix(0.98f, 1.02f, lowSun), glm::mix(1.0f, 1.035f, lowSun),
                             glm::mix(1.0f, 1.01f, lowSun), glm::mix(1.0f, 0.975f, lowSun));
        pc.sun = glm::vec4(sunUv.x, sunUv.y, godRaysIntensity, sunVisible);
        pc.invViewProj = invViewProj;
        pc.lightViewProj = m_lightViewProj;
        pc.cameraPos = glm::vec4(m_cameraPos, 1.0f);
        pc.sunDirWorld = glm::vec4(sunDir, glm::clamp(m_environment.sunIntensity, 0.0f, 1.0f));
        pc.sunColor = glm::vec4(m_environment.sunColor, glm::mix(scatterDensity, 1.05f, lowSun));
        pc.volParams = glm::vec4(static_cast<float>(m_width), static_cast<float>(m_height),
                                 godRaysMaxDist, godRaysStrength);
        pc.proj = m_projection;
        pc.invProj = invProj;
        pc.ssaoParams = glm::vec4(ssaoRadius, ssaoBias, ssaoStrength, ssaoDebug);
        pc.fogColor = glm::vec4(m_environment.fogColor, 1.0f);
        pc.fogParams = glm::vec4(m_environment.fogStart, m_environment.fogEnd,
                                 m_environment.fogEnabled ? 1.0f : 0.0f, 0.0f);
        const float dofStart = m_environment.dofNear;
        const float dofSpan = (m_environment.fogEnd - m_environment.fogStart) * 0.25f;
        const float dofFull = dofStart + glm::max(dofSpan, 40.0f);
        pc.dofParams = glm::vec4(m_environment.dofEnabled ? 1.0f : 0.0f, dofStart, dofFull,
                                 m_environment.dofStrength);
        D3D11_MAPPED_SUBRESOURCE mapped = {};
        if (SUCCEEDED(
                m_context->Map(m_postConstantBuffer.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
            std::memcpy(mapped.pData, &pc, sizeof(pc));
            m_context->Unmap(m_postConstantBuffer.Get(), 0);
        }
        m_context->VSSetConstantBuffers(0, 1, m_postConstantBuffer.GetAddressOf());
        m_context->PSSetConstantBuffers(0, 1, m_postConstantBuffer.GetAddressOf());
    };

    D3D11_VIEWPORT bloomVp = {};
    bloomVp.Width = static_cast<float>(m_bloomWidth);
    bloomVp.Height = static_cast<float>(m_bloomHeight);
    bloomVp.MaxDepth = 1.0f;

    const float black[4] = { 0.0f, 0.0f, 0.0f, 1.0f };

    const bool anyEffect = m_environment.bloomEnabled ||
                           (m_environment.godRaysEnabled && godRaysStrength > 0.001f) ||
                           (m_environment.ssaoEnabled && ssaoStrength > 0.001f) ||
                           m_environment.fogEnabled || m_environment.dofEnabled ||
                           ssaoDebug < 0.0f;
    if (!anyEffect) {
        m_context->OMSetRenderTargets(1, m_renderTarget.GetAddressOf(), nullptr);
        D3D11_VIEWPORT fullVp = {};
        fullVp.Width = static_cast<float>(m_width);
        fullVp.Height = static_cast<float>(m_height);
        fullVp.MaxDepth = 1.0f;
        m_context->RSSetViewports(1, &fullVp);
        setConstants(0.0f, 0.0f);
        m_context->PSSetShader(m_composeSimplePS.Get(), nullptr, 0);
        ID3D11ShaderResourceView* sceneSrv = m_sceneColorSrv.Get();
        m_context->PSSetShaderResources(0, 1, &sceneSrv);
        m_context->Draw(3, 0);
        m_context->PSSetShaderResources(0, 1, nullSrv);
        m_context->OMSetDepthStencilState(m_depthState.Get(), 0);
        return;
    }

    if (m_environment.bloomEnabled) {
        m_context->OMSetRenderTargets(1, m_bloomRtv[0].GetAddressOf(), nullptr);
        m_context->RSSetViewports(1, &bloomVp);
        setConstants(0.0f, 0.0f);
        m_context->PSSetShader(m_brightPS.Get(), nullptr, 0);
        ID3D11ShaderResourceView* sceneSrv = m_sceneColorSrv.Get();
        m_context->PSSetShaderResources(0, 1, &sceneSrv);
        m_context->Draw(3, 0);
        m_context->PSSetShaderResources(0, 2, nullSrv);
    } else {
        m_context->RSSetViewports(1, &bloomVp);
        m_context->ClearRenderTargetView(m_bloomRtv[0].Get(), black);
    }

    m_context->OMSetRenderTargets(1, m_godRaysRtv.GetAddressOf(), nullptr);
    if (m_depthSrv && m_environment.godRaysEnabled && godRaysStrength > 0.001f) {
        setConstants(0.0f, 0.0f);
        m_context->PSSetShader(m_godRaysPS.Get(), nullptr, 0);
        ID3D11ShaderResourceView* volSrv[2] = { m_depthSrv.Get(), m_shadowSrv.Get() };
        m_context->PSSetShaderResources(3, 2, volSrv);
        m_context->Draw(3, 0);
        m_context->PSSetShaderResources(3, 2, nullSrv);
    } else {
        m_context->ClearRenderTargetView(m_godRaysRtv.Get(), black);
    }

    if (m_environment.bloomEnabled) {
        m_context->PSSetShaderResources(0, 2, nullSrv);
        m_context->OMSetRenderTargets(1, m_bloomRtv[1].GetAddressOf(), nullptr);
        setConstants(1.0f, 0.0f);
        m_context->PSSetShader(m_blurPS.Get(), nullptr, 0);
        ID3D11ShaderResourceView* bloom0 = m_bloomSrv[0].Get();
        m_context->PSSetShaderResources(0, 1, &bloom0);
        m_context->Draw(3, 0);

        m_context->PSSetShaderResources(0, 2, nullSrv);
        m_context->OMSetRenderTargets(1, m_bloomRtv[0].GetAddressOf(), nullptr);
        setConstants(0.0f, 1.0f);
        ID3D11ShaderResourceView* bloom1 = m_bloomSrv[1].Get();
        m_context->PSSetShaderResources(0, 1, &bloom1);
        m_context->Draw(3, 0);
    }

    m_context->PSSetShaderResources(0, 2, nullSrv);
    if (m_depthSrv && m_environment.ssaoEnabled && ssaoStrength > 0.001f) {
        m_context->OMSetRenderTargets(1, m_ssaoRtv.GetAddressOf(), nullptr);
        setConstants(0.0f, 0.0f);
        m_context->PSSetShader(m_ssaoPS.Get(), nullptr, 0);
        ID3D11ShaderResourceView* depthForAo = m_depthSrv.Get();
        m_context->PSSetShaderResources(3, 1, &depthForAo);
        m_context->Draw(3, 0);
        m_context->PSSetShaderResources(3, 1, nullSrv);

        m_context->OMSetRenderTargets(1, m_ssaoBlurRtv.GetAddressOf(), nullptr);
        setConstants(0.0f, 0.0f);
        m_context->PSSetShader(m_ssaoBlurPS.Get(), nullptr, 0);
        ID3D11ShaderResourceView* aoForBlur = m_ssaoSrv.Get();
        m_context->PSSetShaderResources(0, 1, &aoForBlur);
        m_context->Draw(3, 0);
        m_context->PSSetShaderResources(0, 1, nullSrv);
    } else {
        const float white[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
        m_context->ClearRenderTargetView(m_ssaoBlurRtv.Get(), white);
    }

    m_context->OMSetRenderTargets(1, m_renderTarget.GetAddressOf(), nullptr);
    D3D11_VIEWPORT fullVp = {};
    fullVp.Width = static_cast<float>(m_width);
    fullVp.Height = static_cast<float>(m_height);
    fullVp.MaxDepth = 1.0f;
    m_context->RSSetViewports(1, &fullVp);
    setConstants(0.0f, 0.0f);
    m_context->PSSetShader(m_compositePS.Get(), nullptr, 0);
    ID3D11ShaderResourceView* compSrv[4] = { m_sceneColorSrv.Get(), m_bloomSrv[0].Get(),
                                             m_godRaysSrv.Get(), m_depthSrv.Get() };
    m_context->PSSetShaderResources(0, 4, compSrv);
    ID3D11ShaderResourceView* aoForComp = m_ssaoBlurSrv.Get();
    m_context->PSSetShaderResources(5, 1, &aoForComp);
    m_context->Draw(3, 0);

    m_context->PSSetShaderResources(0, 6, nullSrv);
    m_context->PSSetShaderResources(5, 1, nullSrv);
    m_context->OMSetDepthStencilState(m_depthState.Get(), 0);
}

MeshHandle Dx11Renderer::CreateMesh(const std::vector<ModelVertex>& vertices,
                                    const std::vector<uint32_t>& indices) {
    if (vertices.empty() || indices.empty()) {
        return kInvalidMesh;
    }

    GpuMesh mesh;
    mesh.indexCount = static_cast<UINT>(indices.size());
    mesh.stride = sizeof(ModelVertex);

    D3D11_BUFFER_DESC vbDesc = {};
    vbDesc.ByteWidth = static_cast<UINT>(vertices.size() * sizeof(ModelVertex));
    vbDesc.Usage = D3D11_USAGE_IMMUTABLE;
    vbDesc.BindFlags = D3D11_BIND_VERTEX_BUFFER;
    D3D11_SUBRESOURCE_DATA vbData = {};
    vbData.pSysMem = vertices.data();
    ThrowIfFailed(m_device->CreateBuffer(&vbDesc, &vbData, mesh.vertexBuffer.GetAddressOf()),
                  "CreateBuffer vertex");

    D3D11_BUFFER_DESC ibDesc = {};
    ibDesc.ByteWidth = static_cast<UINT>(indices.size() * sizeof(uint32_t));
    ibDesc.Usage = D3D11_USAGE_IMMUTABLE;
    ibDesc.BindFlags = D3D11_BIND_INDEX_BUFFER;
    D3D11_SUBRESOURCE_DATA ibData = {};
    ibData.pSysMem = indices.data();
    ThrowIfFailed(m_device->CreateBuffer(&ibDesc, &ibData, mesh.indexBuffer.GetAddressOf()),
                  "CreateBuffer index");

    m_meshes.push_back(std::move(mesh));
    return static_cast<MeshHandle>(m_meshes.size() - 1);
}

MeshHandle Dx11Renderer::CreateDynamicMesh(const std::vector<ModelVertex>& vertices,
                                           const std::vector<uint32_t>& indices) {
    if (vertices.empty() || indices.empty()) {
        return kInvalidMesh;
    }

    GpuMesh mesh;
    mesh.indexCount = static_cast<UINT>(indices.size());
    mesh.stride = sizeof(ModelVertex);
    mesh.vertexCount = static_cast<UINT>(vertices.size());
    mesh.dynamic = true;

    D3D11_BUFFER_DESC vbDesc = {};
    vbDesc.ByteWidth = static_cast<UINT>(vertices.size() * sizeof(ModelVertex));
    vbDesc.Usage = D3D11_USAGE_DYNAMIC;
    vbDesc.BindFlags = D3D11_BIND_VERTEX_BUFFER;
    vbDesc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
    D3D11_SUBRESOURCE_DATA vbData = {};
    vbData.pSysMem = vertices.data();
    ThrowIfFailed(m_device->CreateBuffer(&vbDesc, &vbData, mesh.vertexBuffer.GetAddressOf()),
                  "CreateBuffer dynamic vertex");

    D3D11_BUFFER_DESC ibDesc = {};
    ibDesc.ByteWidth = static_cast<UINT>(indices.size() * sizeof(uint32_t));
    ibDesc.Usage = D3D11_USAGE_IMMUTABLE;
    ibDesc.BindFlags = D3D11_BIND_INDEX_BUFFER;
    D3D11_SUBRESOURCE_DATA ibData = {};
    ibData.pSysMem = indices.data();
    ThrowIfFailed(m_device->CreateBuffer(&ibDesc, &ibData, mesh.indexBuffer.GetAddressOf()),
                  "CreateBuffer dynamic index");

    m_meshes.push_back(std::move(mesh));
    return static_cast<MeshHandle>(m_meshes.size() - 1);
}

void Dx11Renderer::UpdateMeshVertices(MeshHandle mesh, const std::vector<ModelVertex>& vertices) {
    if (mesh == kInvalidMesh || mesh >= m_meshes.size()) {
        return;
    }
    GpuMesh& gpu = m_meshes[mesh];
    if (!gpu.dynamic || !gpu.vertexBuffer || vertices.empty()) {
        return;
    }
    const UINT count = std::min(static_cast<UINT>(vertices.size()), gpu.vertexCount);
    D3D11_MAPPED_SUBRESOURCE mapped = {};
    if (SUCCEEDED(m_context->Map(gpu.vertexBuffer.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
        std::memcpy(mapped.pData, vertices.data(), count * sizeof(ModelVertex));
        m_context->Unmap(gpu.vertexBuffer.Get(), 0);
    }
}

MeshHandle Dx11Renderer::CreateTerrainMesh(const std::vector<TerrainVertex>& vertices,
                                           const std::vector<uint32_t>& indices) {
    if (vertices.empty() || indices.empty()) {
        return kInvalidMesh;
    }

    GpuMesh mesh;
    mesh.indexCount = static_cast<UINT>(indices.size());
    mesh.stride = sizeof(TerrainVertex);

    D3D11_BUFFER_DESC vbDesc = {};
    vbDesc.ByteWidth = static_cast<UINT>(vertices.size() * sizeof(TerrainVertex));
    vbDesc.Usage = D3D11_USAGE_IMMUTABLE;
    vbDesc.BindFlags = D3D11_BIND_VERTEX_BUFFER;
    D3D11_SUBRESOURCE_DATA vbData = {};
    vbData.pSysMem = vertices.data();
    ThrowIfFailed(m_device->CreateBuffer(&vbDesc, &vbData, mesh.vertexBuffer.GetAddressOf()),
                  "CreateBuffer terrain vertex");

    D3D11_BUFFER_DESC ibDesc = {};
    ibDesc.ByteWidth = static_cast<UINT>(indices.size() * sizeof(uint32_t));
    ibDesc.Usage = D3D11_USAGE_IMMUTABLE;
    ibDesc.BindFlags = D3D11_BIND_INDEX_BUFFER;
    D3D11_SUBRESOURCE_DATA ibData = {};
    ibData.pSysMem = indices.data();
    ThrowIfFailed(m_device->CreateBuffer(&ibDesc, &ibData, mesh.indexBuffer.GetAddressOf()),
                  "CreateBuffer terrain index");

    m_meshes.push_back(std::move(mesh));
    return static_cast<MeshHandle>(m_meshes.size() - 1);
}

InstanceBufferHandle Dx11Renderer::CreateInstanceBuffer(const std::vector<glm::mat4>& transforms) {
    if (transforms.empty()) {
        return kInvalidInstanceBuffer;
    }

    GpuInstanceBuffer instance;
    instance.count = static_cast<UINT>(transforms.size());

    D3D11_BUFFER_DESC desc = {};
    desc.ByteWidth = static_cast<UINT>(transforms.size() * sizeof(glm::mat4));
    desc.Usage = D3D11_USAGE_IMMUTABLE;
    desc.BindFlags = D3D11_BIND_VERTEX_BUFFER;
    D3D11_SUBRESOURCE_DATA data = {};
    data.pSysMem = transforms.data();
    ThrowIfFailed(m_device->CreateBuffer(&desc, &data, instance.buffer.GetAddressOf()),
                  "CreateBuffer instance");

    m_instanceBuffers.push_back(std::move(instance));
    return static_cast<InstanceBufferHandle>(m_instanceBuffers.size() - 1);
}

namespace {

bool LoadImageAnyFormat(const std::wstring& path, DirectX::ScratchImage& out) {
    using namespace DirectX;

    auto tryLoad = [&](const std::filesystem::path& file) -> bool {
        std::error_code ec;
        if (!std::filesystem::exists(file, ec)) {
            return false;
        }
        std::wstring ext = file.extension().wstring();
        for (wchar_t& ch : ext) {
            ch = static_cast<wchar_t>(towlower(ch));
        }
        if (ext == L".dds") {
            return SUCCEEDED(LoadFromDDSFile(file.c_str(), DDS_FLAGS_NONE, nullptr, out));
        }
        if (ext == L".tga") {
            return SUCCEEDED(LoadFromTGAFile(file.c_str(), nullptr, out));
        }
        if (ext == L".bmp" || ext == L".png" || ext == L".jpg" || ext == L".jpeg") {
            return SUCCEEDED(LoadFromWICFile(file.c_str(), WIC_FLAGS_NONE, nullptr, out));
        }
        return false;
    };

    const std::filesystem::path original(path);
    if (tryLoad(original)) {
        return true;
    }

    std::wstring ext = original.extension().wstring();
    for (wchar_t& ch : ext) {
        ch = static_cast<wchar_t>(towlower(ch));
    }
    std::filesystem::path alternate = original;
    alternate.replace_extension(ext == L".dds" ? L".tga" : L".dds");
    return tryLoad(alternate);
}

bool HasCutoutAlpha(const DirectX::Image& image) {
    bool hasTransparent = false;
    bool hasOpaque = false;
    for (size_t y = 0; y < image.height; ++y) {
        const uint8_t* row = image.pixels + y * image.rowPitch;
        for (size_t x = 0; x < image.width; ++x) {
            const uint8_t a = row[x * 4 + 3];
            if (a < 16) {
                hasTransparent = true;
            } else if (a > 240) {
                hasOpaque = true;
            }
            if (hasTransparent && hasOpaque) {
                return true;
            }
        }
    }
    return false;
}

void DilateColor(const DirectX::Image& image) {
    const int w = static_cast<int>(image.width);
    const int h = static_cast<int>(image.height);
    const int stride = static_cast<int>(image.rowPitch);
    uint8_t* px = image.pixels;

    std::vector<uint8_t> filled(static_cast<size_t>(w) * h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            filled[y * w + x] = px[y * stride + x * 4 + 3] > 8 ? 1 : 0;
        }
    }

    std::vector<uint8_t> next = filled;
    bool changed = true;
    int passes = 0;
    while (changed && passes < 64) {
        changed = false;
        ++passes;
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                if (filled[y * w + x]) {
                    continue;
                }
                int r = 0;
                int g = 0;
                int b = 0;
                int count = 0;
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (dx == 0 && dy == 0) {
                            continue;
                        }
                        const int nx = x + dx;
                        const int ny = y + dy;
                        if (nx < 0 || ny < 0 || nx >= w || ny >= h || !filled[ny * w + nx]) {
                            continue;
                        }
                        const uint8_t* np = px + ny * stride + nx * 4;
                        r += np[0];
                        g += np[1];
                        b += np[2];
                        ++count;
                    }
                }
                if (count > 0) {
                    uint8_t* dp = px + y * stride + x * 4;
                    dp[0] = static_cast<uint8_t>(r / count);
                    dp[1] = static_cast<uint8_t>(g / count);
                    dp[2] = static_cast<uint8_t>(b / count);
                    next[y * w + x] = 1;
                    changed = true;
                }
            }
        }
        filled = next;
    }
}

float CoverageAtThreshold(const DirectX::Image& image, float threshold) {
    const uint8_t cutoff = static_cast<uint8_t>(std::clamp(threshold, 0.0f, 1.0f) * 255.0f);
    size_t passing = 0;
    const size_t total = image.width * image.height;
    for (size_t y = 0; y < image.height; ++y) {
        const uint8_t* row = image.pixels + y * image.rowPitch;
        for (size_t x = 0; x < image.width; ++x) {
            if (row[x * 4 + 3] >= cutoff) {
                ++passing;
            }
        }
    }
    return total > 0 ? static_cast<float>(passing) / static_cast<float>(total) : 0.0f;
}

void PreserveCoverage(DirectX::ScratchImage& mips, float alphaRef) {
    const DirectX::Image* base = mips.GetImage(0, 0, 0);
    if (base == nullptr) {
        return;
    }
    const float target = CoverageAtThreshold(*base, alphaRef);
    if (target <= 0.001f) {
        return;
    }
    const size_t levels = mips.GetMetadata().mipLevels;
    for (size_t m = 1; m < levels; ++m) {
        const DirectX::Image* img = mips.GetImage(m, 0, 0);
        if (img == nullptr) {
            continue;
        }
        float lo = 0.0f;
        float hi = 8.0f;
        for (int it = 0; it < 12; ++it) {
            const float mid = (lo + hi) * 0.5f;
            const float threshold = mid > 0.0001f ? std::min(alphaRef / mid, 1.0f) : 1.0f;
            if (CoverageAtThreshold(*img, threshold) < target) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        const float scale = (lo + hi) * 0.5f;
        for (size_t y = 0; y < img->height; ++y) {
            uint8_t* row = img->pixels + y * img->rowPitch;
            for (size_t x = 0; x < img->width; ++x) {
                const float a = static_cast<float>(row[x * 4 + 3]) * scale;
                row[x * 4 + 3] = static_cast<uint8_t>(std::clamp(a, 0.0f, 255.0f));
            }
        }
    }
}

}

TextureHandle Dx11Renderer::CreateTextureFromFile(const std::wstring& path, bool generateMips) {
    using namespace DirectX;

    ScratchImage loaded;
    if (!LoadImageAnyFormat(path, loaded)) {
        return kInvalidTexture;
    }

    ScratchImage rgba;
    if (IsCompressed(loaded.GetMetadata().format)) {
        if (FAILED(Decompress(loaded.GetImages(), loaded.GetImageCount(), loaded.GetMetadata(),
                              DXGI_FORMAT_R8G8B8A8_UNORM, rgba))) {
            return kInvalidTexture;
        }
    } else if (BitsPerPixel(loaded.GetMetadata().format) != 32) {
        if (FAILED(Convert(loaded.GetImages(), loaded.GetImageCount(), loaded.GetMetadata(),
                           DXGI_FORMAT_R8G8B8A8_UNORM, TEX_FILTER_DEFAULT, TEX_THRESHOLD_DEFAULT,
                           rgba))) {
            return kInvalidTexture;
        }
    } else {
        rgba = std::move(loaded);
    }

    const Image* base = rgba.GetImage(0, 0, 0);
    const bool foliage = base != nullptr && BitsPerPixel(rgba.GetMetadata().format) == 32 &&
                         HasCutoutAlpha(*base);
    if (foliage) {
        DilateColor(*base);
    }

    const ScratchImage* source = &rgba;
    ScratchImage mipped;
    if (!generateMips) {
        const DXGI_FORMAT f = rgba.GetMetadata().format;
        if (f == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB) {
            rgba.OverrideFormat(DXGI_FORMAT_R8G8B8A8_UNORM);
        } else if (f == DXGI_FORMAT_B8G8R8A8_UNORM_SRGB) {
            rgba.OverrideFormat(DXGI_FORMAT_B8G8R8A8_UNORM);
        }
        source = &rgba;
    } else if (foliage) {
        ScratchImage single;
        if (SUCCEEDED(single.InitializeFromImage(*base)) &&
            SUCCEEDED(GenerateMipMaps(*single.GetImage(0, 0, 0), TEX_FILTER_DEFAULT, 0, mipped))) {
            PreserveCoverage(mipped, 0.35f);
            source = &mipped;
        }
    } else if (rgba.GetMetadata().mipLevels <= 1) {
        if (SUCCEEDED(GenerateMipMaps(rgba.GetImages(), rgba.GetImageCount(), rgba.GetMetadata(),
                                      TEX_FILTER_DEFAULT, 0, mipped))) {
            source = &mipped;
        }
    }

    ComPtr<ID3D11ShaderResourceView> srv;
    if (FAILED(CreateShaderResourceView(m_device.Get(), source->GetImages(), source->GetImageCount(),
                                        source->GetMetadata(), srv.GetAddressOf()))) {
        return kInvalidTexture;
    }

    m_textures.push_back(srv);
    return static_cast<TextureHandle>(m_textures.size() - 1);
}

Dx11Renderer::ComPtr<ID3D11ShaderResourceView> Dx11Renderer::MakeSrvFromPixels(int width, int height,
                                                                              const uint8_t* rgba) {
    using namespace DirectX;
    if (width <= 0 || height <= 0 || rgba == nullptr) {
        return nullptr;
    }

    Image image = {};
    image.width = static_cast<size_t>(width);
    image.height = static_cast<size_t>(height);
    image.format = DXGI_FORMAT_R8G8B8A8_UNORM;
    image.rowPitch = static_cast<size_t>(width) * 4;
    image.slicePitch = image.rowPitch * static_cast<size_t>(height);
    image.pixels = const_cast<uint8_t*>(rgba);

    ScratchImage base;
    if (FAILED(base.InitializeFromImage(image))) {
        return nullptr;
    }

    const Image* base0 = base.GetImage(0, 0, 0);
    const bool foliage = base0 != nullptr && HasCutoutAlpha(*base0);
    if (foliage) {
        DilateColor(*base0);
    }

    ScratchImage mipped;
    const ScratchImage* source = &base;
    if (SUCCEEDED(GenerateMipMaps(*base.GetImage(0, 0, 0), TEX_FILTER_DEFAULT, 0, mipped))) {
        if (foliage) {
            PreserveCoverage(mipped, 0.35f);
        }
        source = &mipped;
    }

    ComPtr<ID3D11ShaderResourceView> srv;
    if (FAILED(CreateShaderResourceView(m_device.Get(), source->GetImages(),
                                        source->GetImageCount(), source->GetMetadata(),
                                        srv.GetAddressOf()))) {
        return nullptr;
    }
    return srv;
}

Dx11Renderer::ComPtr<ID3D11ShaderResourceView> Dx11Renderer::MakeSrvFromDdsMemory(const uint8_t* data,
                                                                                 size_t size) {
    using namespace DirectX;
    if (data == nullptr || size == 0) {
        return nullptr;
    }

    ScratchImage loaded;
    if (FAILED(LoadFromDDSMemory(data, size, DDS_FLAGS_NONE, nullptr, loaded))) {
        return nullptr;
    }

    switch (loaded.GetMetadata().format) {
        case DXGI_FORMAT_BC1_UNORM_SRGB:
            loaded.OverrideFormat(DXGI_FORMAT_BC1_UNORM);
            break;
        case DXGI_FORMAT_BC2_UNORM_SRGB:
            loaded.OverrideFormat(DXGI_FORMAT_BC2_UNORM);
            break;
        case DXGI_FORMAT_BC3_UNORM_SRGB:
            loaded.OverrideFormat(DXGI_FORMAT_BC3_UNORM);
            break;
        case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
            loaded.OverrideFormat(DXGI_FORMAT_R8G8B8A8_UNORM);
            break;
        case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
            loaded.OverrideFormat(DXGI_FORMAT_B8G8R8A8_UNORM);
            break;
        default:
            break;
    }

    ComPtr<ID3D11ShaderResourceView> srv;
    if (FAILED(CreateShaderResourceView(m_device.Get(), loaded.GetImages(), loaded.GetImageCount(),
                                        loaded.GetMetadata(), srv.GetAddressOf()))) {
        return nullptr;
    }
    return srv;
}

TextureHandle Dx11Renderer::CreateTextureFromPixels(int width, int height, const uint8_t* rgba) {
    ComPtr<ID3D11ShaderResourceView> srv = MakeSrvFromPixels(width, height, rgba);
    if (!srv) {
        return kInvalidTexture;
    }
    m_textures.push_back(srv);
    return static_cast<TextureHandle>(m_textures.size() - 1);
}

TextureHandle Dx11Renderer::CreateTextureFromDdsMemory(const uint8_t* data, size_t size) {
    ComPtr<ID3D11ShaderResourceView> srv = MakeSrvFromDdsMemory(data, size);
    if (!srv) {
        return kInvalidTexture;
    }
    m_textures.push_back(srv);
    return static_cast<TextureHandle>(m_textures.size() - 1);
}

Dx11Renderer::ComPtr<ID3D11ShaderResourceView> Dx11Renderer::MakeSrvFromCpuTexture(
    const CpuTexture& texture) {
    if (!texture.ddsBytes.empty()) {
        return MakeSrvFromDdsMemory(texture.ddsBytes.data(), texture.ddsBytes.size());
    }
    if (texture.image.Valid()) {
        return MakeSrvFromPixels(texture.image.width, texture.image.height,
                                 texture.image.rgba.data());
    }
    return nullptr;
}

std::vector<TextureHandle> Dx11Renderer::CreateTexturesParallel(
    const std::vector<const CpuTexture*>& textures) {
    const size_t count = textures.size();
    std::vector<ComPtr<ID3D11ShaderResourceView>> srvs(count);

    std::atomic<size_t> nextIndex{ 0 };
    const unsigned int hardware = std::thread::hardware_concurrency();
    const size_t threadCount =
        std::getenv("SHAIYA_SERIAL_TEX") != nullptr
            ? 1
            : std::max<size_t>(1, std::min<size_t>(count, hardware == 0 ? 4 : hardware));
    const auto worker = [&]() {
        const HRESULT comHr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        for (;;) {
            const size_t i = nextIndex.fetch_add(1);
            if (i >= count) {
                break;
            }
            if (textures[i] != nullptr) {
                srvs[i] = MakeSrvFromCpuTexture(*textures[i]);
            }
        }
        if (SUCCEEDED(comHr)) {
            CoUninitialize();
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(threadCount);
    for (size_t t = 0; t < threadCount; ++t) {
        pool.emplace_back(worker);
    }
    for (std::thread& thread : pool) {
        thread.join();
    }

    std::vector<TextureHandle> handles(count, kInvalidTexture);
    for (size_t i = 0; i < count; ++i) {
        if (!srvs[i] && textures[i] != nullptr) {
            srvs[i] = MakeSrvFromCpuTexture(*textures[i]);
        }
        if (srvs[i]) {
            m_textures.push_back(srvs[i]);
            handles[i] = static_cast<TextureHandle>(m_textures.size() - 1);
        }
    }
    return handles;
}

TextureHandle Dx11Renderer::CreateStitchedTexture(int gridDim, const std::vector<StitchTile>& tiles,
                                                  uint8_t fill) {
    using namespace DirectX;
    if (gridDim < 1 || tiles.empty()) {
        return kInvalidTexture;
    }

    struct Loaded {
        int row = 0;
        int col = 0;
        ScratchImage image;
    };
    std::vector<Loaded> loaded;
    size_t tileWidth = 0;
    size_t tileHeight = 0;

    for (const StitchTile& tile : tiles) {
        ScratchImage raw;
        if (!LoadImageAnyFormat(tile.path, raw)) {
            continue;
        }
        ScratchImage rgba;
        if (IsCompressed(raw.GetMetadata().format)) {
            if (FAILED(Decompress(raw.GetImages(), raw.GetImageCount(), raw.GetMetadata(),
                                  DXGI_FORMAT_R8G8B8A8_UNORM, rgba))) {
                continue;
            }
        } else if (raw.GetMetadata().format != DXGI_FORMAT_R8G8B8A8_UNORM) {
            if (FAILED(Convert(raw.GetImages(), raw.GetImageCount(), raw.GetMetadata(),
                               DXGI_FORMAT_R8G8B8A8_UNORM, TEX_FILTER_DEFAULT, TEX_THRESHOLD_DEFAULT,
                               rgba))) {
                continue;
            }
        } else {
            rgba = std::move(raw);
        }

        if (tileWidth == 0) {
            tileWidth = rgba.GetMetadata().width;
            tileHeight = rgba.GetMetadata().height;
        }

        Loaded entry;
        entry.row = tile.row;
        entry.col = tile.col;
        entry.image = std::move(rgba);
        loaded.push_back(std::move(entry));
    }

    if (loaded.empty() || tileWidth == 0) {
        return kInvalidTexture;
    }

    const size_t atlasWidth = tileWidth * static_cast<size_t>(gridDim);
    const size_t atlasHeight = tileHeight * static_cast<size_t>(gridDim);
    std::vector<uint8_t> buffer(atlasWidth * atlasHeight * 4, fill);

    for (const Loaded& entry : loaded) {
        const Image* src = entry.image.GetImage(0, 0, 0);
        if (src == nullptr) {
            continue;
        }
        const size_t offsetX = static_cast<size_t>(entry.col) * tileWidth;
        const size_t offsetY = static_cast<size_t>(entry.row) * tileHeight;
        const size_t copyWidth = std::min(tileWidth, src->width);
        const size_t copyHeight = std::min(tileHeight, src->height);
        for (size_t y = 0; y < copyHeight; ++y) {
            const uint8_t* srcRow = src->pixels + y * src->rowPitch;
            uint8_t* dstRow = buffer.data() + ((offsetY + y) * atlasWidth + offsetX) * 4;
            std::memcpy(dstRow, srcRow, copyWidth * 4);
        }
    }

    Image combined = {};
    combined.width = atlasWidth;
    combined.height = atlasHeight;
    combined.format = DXGI_FORMAT_R8G8B8A8_UNORM;
    combined.rowPitch = atlasWidth * 4;
    combined.slicePitch = atlasWidth * atlasHeight * 4;
    combined.pixels = buffer.data();

    ScratchImage base;
    if (FAILED(base.InitializeFromImage(combined))) {
        return kInvalidTexture;
    }

    ScratchImage mipped;
    const ScratchImage* source = &base;
    if (SUCCEEDED(GenerateMipMaps(*base.GetImage(0, 0, 0), TEX_FILTER_DEFAULT, 0, mipped))) {
        source = &mipped;
    }

    ComPtr<ID3D11ShaderResourceView> srv;
    if (FAILED(CreateShaderResourceView(m_device.Get(), source->GetImages(), source->GetImageCount(),
                                        source->GetMetadata(), srv.GetAddressOf()))) {
        return kInvalidTexture;
    }

    m_textures.push_back(srv);
    return static_cast<TextureHandle>(m_textures.size() - 1);
}

void* Dx11Renderer::ImGuiTextureId(TextureHandle handle) {
    if (handle == kInvalidTexture || handle >= m_textures.size()) {
        return nullptr;
    }
    return m_textures[handle].Get();
}

Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> Dx11Renderer::SrvFor(TextureHandle handle) const {
    if (handle == kInvalidTexture || handle >= m_textures.size()) {
        return m_whiteTexture;
    }
    return m_textures[handle];
}

void Dx11Renderer::SetCamera(const glm::mat4& view, const glm::mat4& projection) {
    m_view = view;
    m_projection = projection;
    m_cameraPos = glm::vec3(glm::inverse(view)[3]);
}

void Dx11Renderer::SetEnvironment(const EnvironmentParams& environment) {
    m_environment = environment;
}

VideoMemoryStats Dx11Renderer::QueryVideoMemory() {
    VideoMemoryStats stats;
    if (!m_dxgiAdapter && m_device) {
        ComPtr<IDXGIDevice> dxgiDevice;
        if (SUCCEEDED(m_device.As(&dxgiDevice))) {
            ComPtr<IDXGIAdapter> adapter;
            if (SUCCEEDED(dxgiDevice->GetAdapter(adapter.GetAddressOf()))) {
                adapter.As(&m_dxgiAdapter);
            }
        }
    }
    if (m_dxgiAdapter) {
        DXGI_QUERY_VIDEO_MEMORY_INFO info = {};
        if (SUCCEEDED(
                m_dxgiAdapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))) {
            stats.usedBytes = info.CurrentUsage;
            stats.budgetBytes = info.Budget;
            stats.valid = true;
        }
    }
    return stats;
}

void Dx11Renderer::EnsureGpuQueries() {
    if (m_gpuDisjoint[0]) {
        return;
    }
    D3D11_QUERY_DESC disjointDesc = {};
    disjointDesc.Query = D3D11_QUERY_TIMESTAMP_DISJOINT;
    D3D11_QUERY_DESC tsDesc = {};
    tsDesc.Query = D3D11_QUERY_TIMESTAMP;
    for (int p = 0; p < 2; ++p) {
        m_device->CreateQuery(&disjointDesc, m_gpuDisjoint[p].GetAddressOf());
        for (int i = 0; i < kMaxGpuZones; ++i) {
            m_device->CreateQuery(&tsDesc, m_gpuTimestamps[p][i].GetAddressOf());
        }
    }
}

void Dx11Renderer::GpuMark(const char* label) {
    const int p = m_gpuFrameParity;
    const int i = m_gpuZoneCount[p];
    if (!m_gpuDisjoint[p] || i >= kMaxGpuZones) {
        return;
    }
    m_context->End(m_gpuTimestamps[p][i].Get());
    m_gpuZoneLabels[p][i] = label;
    m_gpuZoneCount[p] = i + 1;
}

void Dx11Renderer::ResolveGpuTimings(int parity) {
    D3D11_QUERY_DATA_TIMESTAMP_DISJOINT disjoint = {};
    if (m_context->GetData(m_gpuDisjoint[parity].Get(), &disjoint, sizeof(disjoint), 0) != S_OK) {
        return;
    }
    if (disjoint.Disjoint || disjoint.Frequency == 0) {
        return;
    }
    const int count = m_gpuZoneCount[parity];
    UINT64 stamps[kMaxGpuZones] = {};
    for (int i = 0; i < count; ++i) {
        if (m_context->GetData(m_gpuTimestamps[parity][i].Get(), &stamps[i], sizeof(UINT64), 0) !=
            S_OK) {
            return;
        }
    }
    m_gpuTimings.clear();
    for (int i = 1; i < count; ++i) {
        const double ms =
            static_cast<double>(stamps[i] - stamps[i - 1]) / disjoint.Frequency * 1000.0;
        m_gpuTimings.emplace_back(m_gpuZoneLabels[parity][i], static_cast<float>(ms));
    }
    if (count >= 2) {
        const double ms =
            static_cast<double>(stamps[count - 1] - stamps[0]) / disjoint.Frequency * 1000.0;
        m_gpuTimings.emplace_back("GPU total", static_cast<float>(ms));
    }
}

void Dx11Renderer::BeginFrame(const Color& clearColor) {
    EnsureGpuQueries();
    if (m_gpuDisjoint[m_gpuFrameParity]) {
        m_context->Begin(m_gpuDisjoint[m_gpuFrameParity].Get());
    }
    m_gpuZoneCount[m_gpuFrameParity] = 0;
    m_shadowMapValid = false;
    GpuMark("begin");

    const float rgba[4] = { clearColor.r, clearColor.g, clearColor.b, clearColor.a };
    m_context->ClearRenderTargetView(m_sceneColorRtv.Get(), rgba);
    m_context->ClearDepthStencilView(
        m_depthStencil.Get(), D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, 0.0f, 0);

    m_context->OMSetRenderTargets(1, m_sceneColorRtv.GetAddressOf(), m_depthStencil.Get());
    m_context->OMSetDepthStencilState(m_depthState.Get(), 0);
    m_context->OMSetBlendState(nullptr, nullptr, 0xFFFFFFFFu);
    m_context->RSSetState(m_rasterizerState.Get());

    D3D11_VIEWPORT viewport = {};
    viewport.Width = static_cast<float>(m_width);
    viewport.Height = static_cast<float>(m_height);
    viewport.MinDepth = 0.0f;
    viewport.MaxDepth = 1.0f;
    m_context->RSSetViewports(1, &viewport);

    m_context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

    UpdateModelConstants();
}

void Dx11Renderer::UpdateModelConstants() {
    TransformConstants constants;
    constants.viewProj = m_projection * m_view;
    constants.lightViewProj = m_lightViewProj;
    constants.cameraPos = glm::vec4(m_cameraPos, 1.0f);
    constants.sunDir = glm::vec4(m_environment.sunDirection, m_environment.sunIntensity);
    constants.sunColor = glm::vec4(m_environment.sunColor, 1.0f);
    constants.ambientColor = glm::vec4(m_environment.ambientColor, m_shadowMapValid ? 1.0f : 0.0f);
    constants.fogColor = glm::vec4(m_environment.fogColor, 1.0f);
    constants.fogParams = glm::vec4(m_environment.fogStart, m_environment.fogEnd,
                                    m_environment.shadowFloor,
                                    LowSunFactor(glm::normalize(m_environment.sunDirection),
                                                 m_environment.sunIntensity));
    constants.clipPlane = m_reflectionPass ? glm::vec4(0.0f, 1.0f, 0.0f, -m_reflectionWaterHeight)
                                           : glm::vec4(0.0f);

    D3D11_MAPPED_SUBRESOURCE mapped = {};
    if (SUCCEEDED(m_context->Map(m_constantBuffer.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
        std::memcpy(mapped.pData, &constants, sizeof(constants));
        m_context->Unmap(m_constantBuffer.Get(), 0);
    }
}

void Dx11Renderer::DrawSky(const SkyParams& sky) {
    SkyConstants constants;
    constants.invViewProj = glm::inverse(m_projection * m_view);
    constants.cameraPos = glm::vec4(m_cameraPos, 1.0f);
    constants.sunDir = glm::vec4(glm::normalize(sky.sunDirection), sky.sunIntensity);
    constants.sunDiscColor = glm::vec4(sky.sunDiscColor, 1.0f);
    constants.zenithColor = glm::vec4(sky.zenithColor * sky.skyTint, 1.0f);
    constants.horizonColor = glm::vec4(sky.horizonColor * sky.skyTint, 1.0f);
    constants.fogColor = glm::vec4(sky.fogColor, 1.0f);
    const float hasSky = sky.skyTexA != kInvalidTexture ? 1.0f : 0.0f;
    const float hasCloud = sky.cloudTexA != kInvalidTexture ? 1.0f : 0.0f;
    constants.params = glm::vec4(sky.blend, sky.cloudScroll, hasSky, hasCloud);

    D3D11_MAPPED_SUBRESOURCE mapped = {};
    if (SUCCEEDED(m_context->Map(m_skyConstantBuffer.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
        std::memcpy(mapped.pData, &constants, sizeof(constants));
        m_context->Unmap(m_skyConstantBuffer.Get(), 0);
    }

    auto cloudSrv = [&](TextureHandle handle) {
        return handle == kInvalidTexture ? m_transparentTexture.Get() : SrvFor(handle).Get();
    };
    ID3D11ShaderResourceView* srvs[4] = { SrvFor(sky.skyTexA).Get(), SrvFor(sky.skyTexB).Get(),
                                          cloudSrv(sky.cloudTexA), cloudSrv(sky.cloudTexB) };

    m_context->OMSetDepthStencilState(m_skyDepthState.Get(), 0);
    m_context->IASetInputLayout(nullptr);
    ID3D11Buffer* noBuffer = nullptr;
    const UINT zero = 0;
    m_context->IASetVertexBuffers(0, 1, &noBuffer, &zero, &zero);
    m_context->IASetIndexBuffer(nullptr, DXGI_FORMAT_R32_UINT, 0);
    m_context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    m_context->VSSetShader(m_skyVS.Get(), nullptr, 0);
    m_context->PSSetShader(m_skyPS.Get(), nullptr, 0);
    m_context->VSSetConstantBuffers(0, 1, m_skyConstantBuffer.GetAddressOf());
    m_context->PSSetConstantBuffers(0, 1, m_skyConstantBuffer.GetAddressOf());
    m_context->PSSetShaderResources(0, 4, srvs);
    m_context->PSSetSamplers(0, 1, m_sampler.GetAddressOf());
    m_context->Draw(3, 0);

    m_context->OMSetDepthStencilState(m_depthState.Get(), 0);
}

void Dx11Renderer::DrawMeshInstanced(MeshHandle mesh, TextureHandle texture,
                                     InstanceBufferHandle instances) {
    if (mesh == kInvalidMesh || mesh >= m_meshes.size()) {
        return;
    }
    if (instances == kInvalidInstanceBuffer || instances >= m_instanceBuffers.size()) {
        return;
    }
    const GpuMesh& gpu = m_meshes[mesh];
    const GpuInstanceBuffer& instanceBuffer = m_instanceBuffers[instances];

    ID3D11ShaderResourceView* albedo = SrvFor(texture).Get();
    ID3D11Buffer* vertexBuffers[2] = { gpu.vertexBuffer.Get(), instanceBuffer.buffer.Get() };
    const UINT strides[2] = { gpu.stride, static_cast<UINT>(sizeof(glm::mat4)) };
    const UINT offsets[2] = { 0, 0 };

    m_context->IASetInputLayout(m_inputLayout.Get());
    m_context->IASetVertexBuffers(0, 2, vertexBuffers, strides, offsets);
    m_context->IASetIndexBuffer(gpu.indexBuffer.Get(), DXGI_FORMAT_R32_UINT, 0);

    if (m_shadowPass) {
        m_context->VSSetShader(m_modelShadowVS.Get(), nullptr, 0);
        m_context->PSSetShader(m_modelShadowPS.Get(), nullptr, 0);
        m_context->VSSetConstantBuffers(0, 1, m_shadowConstantBuffer.GetAddressOf());
        m_context->PSSetShaderResources(0, 1, &albedo);
        m_context->PSSetSamplers(0, 1, m_sampler.GetAddressOf());
        m_context->DrawIndexedInstanced(gpu.indexCount, instanceBuffer.count, 0, 0, 0);
        return;
    }

    ID3D11ShaderResourceView* srvs[2] = { albedo, m_shadowSrv.Get() };
    ID3D11SamplerState* samplers[2] = { m_sampler.Get(), m_shadowSampler.Get() };
    m_context->VSSetShader(m_vertexShader.Get(), nullptr, 0);
    m_context->PSSetShader(m_pixelShader.Get(), nullptr, 0);
    m_context->VSSetConstantBuffers(0, 1, m_constantBuffer.GetAddressOf());
    m_context->PSSetConstantBuffers(0, 1, m_constantBuffer.GetAddressOf());
    m_context->PSSetShaderResources(0, 2, srvs);
    m_context->PSSetSamplers(0, 2, samplers);
    m_context->OMSetBlendState(m_alphaToCoverageState.Get(), nullptr, 0xFFFFFFFFu);
    m_context->DrawIndexedInstanced(gpu.indexCount, instanceBuffer.count, 0, 0, 0);
}

void Dx11Renderer::DrawMeshInstancedDynamic(MeshHandle mesh, TextureHandle texture,
                                            const std::vector<glm::mat4>& transforms) {
    if (mesh == kInvalidMesh || mesh >= m_meshes.size() || transforms.empty()) {
        return;
    }
    const GpuMesh& gpu = m_meshes[mesh];
    const UINT count = static_cast<UINT>(transforms.size());

    constexpr uint32_t kMinBatchCapacity = 1u << 17;
    if (count > m_dynamicBatchCapacity) {
        uint32_t capacity = m_dynamicBatchCapacity > 0 ? m_dynamicBatchCapacity : kMinBatchCapacity;
        while (capacity < count) {
            capacity *= 2;
        }
        D3D11_BUFFER_DESC desc = {};
        desc.ByteWidth = capacity * static_cast<UINT>(sizeof(glm::mat4));
        desc.Usage = D3D11_USAGE_DYNAMIC;
        desc.BindFlags = D3D11_BIND_VERTEX_BUFFER;
        desc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
        m_dynamicBatchBuffer.Reset();
        ThrowIfFailed(m_device->CreateBuffer(&desc, nullptr, m_dynamicBatchBuffer.GetAddressOf()),
                      "CreateBuffer dynamic batch");
        m_dynamicBatchCapacity = capacity;
        m_dynamicBatchOffset = 0;
    }

    D3D11_MAP mapType = D3D11_MAP_WRITE_NO_OVERWRITE;
    if (m_dynamicBatchOffset + count > m_dynamicBatchCapacity) {
        m_dynamicBatchOffset = 0;
        mapType = D3D11_MAP_WRITE_DISCARD;
    }

    D3D11_MAPPED_SUBRESOURCE mapped = {};
    if (SUCCEEDED(m_context->Map(m_dynamicBatchBuffer.Get(), 0, mapType, 0, &mapped))) {
        std::memcpy(static_cast<glm::mat4*>(mapped.pData) + m_dynamicBatchOffset, transforms.data(),
                    count * sizeof(glm::mat4));
        m_context->Unmap(m_dynamicBatchBuffer.Get(), 0);
    }
    const UINT startInstance = m_dynamicBatchOffset;
    m_dynamicBatchOffset += count;

    ID3D11ShaderResourceView* albedo = SrvFor(texture).Get();
    ID3D11Buffer* vertexBuffers[2] = { gpu.vertexBuffer.Get(), m_dynamicBatchBuffer.Get() };
    const UINT strides[2] = { gpu.stride, static_cast<UINT>(sizeof(glm::mat4)) };
    const UINT offsets[2] = { 0, 0 };

    m_context->IASetInputLayout(m_inputLayout.Get());
    m_context->IASetVertexBuffers(0, 2, vertexBuffers, strides, offsets);
    m_context->IASetIndexBuffer(gpu.indexBuffer.Get(), DXGI_FORMAT_R32_UINT, 0);

    if (m_shadowPass) {
        m_context->VSSetShader(m_modelShadowVS.Get(), nullptr, 0);
        m_context->PSSetShader(m_modelShadowPS.Get(), nullptr, 0);
        m_context->VSSetConstantBuffers(0, 1, m_shadowConstantBuffer.GetAddressOf());
        m_context->PSSetShaderResources(0, 1, &albedo);
        m_context->PSSetSamplers(0, 1, m_sampler.GetAddressOf());
        m_context->DrawIndexedInstanced(gpu.indexCount, count, 0, 0, startInstance);
        return;
    }

    ID3D11ShaderResourceView* srvs[2] = { albedo, m_shadowSrv.Get() };
    ID3D11SamplerState* samplers[2] = { m_sampler.Get(), m_shadowSampler.Get() };
    m_context->VSSetShader(m_vertexShader.Get(), nullptr, 0);
    m_context->PSSetShader(m_pixelShader.Get(), nullptr, 0);
    m_context->VSSetConstantBuffers(0, 1, m_constantBuffer.GetAddressOf());
    m_context->PSSetConstantBuffers(0, 1, m_constantBuffer.GetAddressOf());
    m_context->PSSetShaderResources(0, 2, srvs);
    m_context->PSSetSamplers(0, 2, samplers);
    m_context->OMSetBlendState(m_alphaToCoverageState.Get(), nullptr, 0xFFFFFFFFu);
    m_context->DrawIndexedInstanced(gpu.indexCount, count, 0, 0, startInstance);
}

void Dx11Renderer::DrawInstanceBatches(const std::vector<glm::mat4>& transforms,
                                       const std::vector<InstanceBatch>& batches) {
    const UINT total = static_cast<UINT>(transforms.size());
    if (total == 0 || batches.empty()) {
        return;
    }

    constexpr uint32_t kMinBatchCapacity = 1u << 17;
    if (total > m_dynamicBatchCapacity) {
        uint32_t capacity = m_dynamicBatchCapacity > 0 ? m_dynamicBatchCapacity : kMinBatchCapacity;
        while (capacity < total) {
            capacity *= 2;
        }
        D3D11_BUFFER_DESC desc = {};
        desc.ByteWidth = capacity * static_cast<UINT>(sizeof(glm::mat4));
        desc.Usage = D3D11_USAGE_DYNAMIC;
        desc.BindFlags = D3D11_BIND_VERTEX_BUFFER;
        desc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
        m_dynamicBatchBuffer.Reset();
        ThrowIfFailed(m_device->CreateBuffer(&desc, nullptr, m_dynamicBatchBuffer.GetAddressOf()),
                      "CreateBuffer dynamic batch");
        m_dynamicBatchCapacity = capacity;
        m_dynamicBatchOffset = 0;
    }

    D3D11_MAP mapType = D3D11_MAP_WRITE_NO_OVERWRITE;
    if (m_dynamicBatchOffset + total > m_dynamicBatchCapacity) {
        m_dynamicBatchOffset = 0;
        mapType = D3D11_MAP_WRITE_DISCARD;
    }
    D3D11_MAPPED_SUBRESOURCE mapped = {};
    if (SUCCEEDED(m_context->Map(m_dynamicBatchBuffer.Get(), 0, mapType, 0, &mapped))) {
        std::memcpy(static_cast<glm::mat4*>(mapped.pData) + m_dynamicBatchOffset, transforms.data(),
                    total * sizeof(glm::mat4));
        m_context->Unmap(m_dynamicBatchBuffer.Get(), 0);
    }
    const UINT base = m_dynamicBatchOffset;
    m_dynamicBatchOffset += total;

    const UINT instanceStride = static_cast<UINT>(sizeof(glm::mat4));
    m_context->IASetInputLayout(m_inputLayout.Get());

    auto drawBatch = [&](const InstanceBatch& batch) {
        if (batch.count == 0 || batch.mesh == kInvalidMesh || batch.mesh >= m_meshes.size()) {
            return;
        }
        const GpuMesh& gpu = m_meshes[batch.mesh];
        ID3D11ShaderResourceView* albedo = SrvFor(batch.texture).Get();
        ID3D11Buffer* vertexBuffers[2] = { gpu.vertexBuffer.Get(), m_dynamicBatchBuffer.Get() };
        const UINT strides[2] = { gpu.stride, instanceStride };
        const UINT offsets[2] = { 0, 0 };
        m_context->IASetVertexBuffers(0, 2, vertexBuffers, strides, offsets);
        m_context->IASetIndexBuffer(gpu.indexBuffer.Get(), DXGI_FORMAT_R32_UINT, 0);
        m_context->PSSetShaderResources(0, 1, &albedo);
        m_context->DrawIndexedInstanced(gpu.indexCount, batch.count, 0, 0, base + batch.start);
    };

    if (m_shadowPass) {
        m_context->VSSetShader(m_modelShadowVS.Get(), nullptr, 0);
        m_context->PSSetShader(m_modelShadowPS.Get(), nullptr, 0);
        m_context->VSSetConstantBuffers(0, 1, m_shadowConstantBuffer.GetAddressOf());
        m_context->PSSetSamplers(0, 1, m_sampler.GetAddressOf());
        for (const InstanceBatch& batch : batches) {
            drawBatch(batch);
        }
        return;
    }

    m_context->VSSetShader(m_vertexShader.Get(), nullptr, 0);
    m_context->VSSetConstantBuffers(0, 1, m_constantBuffer.GetAddressOf());
    m_context->PSSetConstantBuffers(0, 1, m_constantBuffer.GetAddressOf());
    ID3D11SamplerState* samplers[2] = { m_sampler.Get(), m_shadowSampler.Get() };
    m_context->PSSetSamplers(0, 2, samplers);
    m_context->PSSetShaderResources(1, 1, m_shadowSrv.GetAddressOf());

    m_context->PSSetShader(m_pixelShader.Get(), nullptr, 0);
    m_context->OMSetBlendState(m_alphaToCoverageState.Get(), nullptr, 0xFFFFFFFFu);
    for (const InstanceBatch& batch : batches) {
        drawBatch(batch);
    }
}

void Dx11Renderer::DrawMesh(MeshHandle mesh, TextureHandle texture, const glm::mat4& world) {
    if (mesh == kInvalidMesh || mesh >= m_meshes.size()) {
        return;
    }
    const GpuMesh& gpu = m_meshes[mesh];

    if (!m_dynamicInstanceBuffer) {
        D3D11_BUFFER_DESC desc = {};
        desc.ByteWidth = static_cast<UINT>(sizeof(glm::mat4));
        desc.Usage = D3D11_USAGE_DYNAMIC;
        desc.BindFlags = D3D11_BIND_VERTEX_BUFFER;
        desc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
        ThrowIfFailed(
            m_device->CreateBuffer(&desc, nullptr, m_dynamicInstanceBuffer.GetAddressOf()),
            "CreateBuffer dynamic instance");
    }

    D3D11_MAPPED_SUBRESOURCE mapped = {};
    if (SUCCEEDED(m_context->Map(m_dynamicInstanceBuffer.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0,
                                 &mapped))) {
        std::memcpy(mapped.pData, glm::value_ptr(world), sizeof(glm::mat4));
        m_context->Unmap(m_dynamicInstanceBuffer.Get(), 0);
    }

    ID3D11ShaderResourceView* albedo = SrvFor(texture).Get();
    ID3D11Buffer* vertexBuffers[2] = { gpu.vertexBuffer.Get(), m_dynamicInstanceBuffer.Get() };
    const UINT strides[2] = { gpu.stride, static_cast<UINT>(sizeof(glm::mat4)) };
    const UINT offsets[2] = { 0, 0 };

    m_context->IASetInputLayout(m_inputLayout.Get());
    m_context->IASetVertexBuffers(0, 2, vertexBuffers, strides, offsets);
    m_context->IASetIndexBuffer(gpu.indexBuffer.Get(), DXGI_FORMAT_R32_UINT, 0);

    if (m_shadowPass) {
        m_context->VSSetShader(m_modelShadowVS.Get(), nullptr, 0);
        m_context->PSSetShader(m_modelShadowPS.Get(), nullptr, 0);
        m_context->VSSetConstantBuffers(0, 1, m_shadowConstantBuffer.GetAddressOf());
        m_context->PSSetShaderResources(0, 1, &albedo);
        m_context->PSSetSamplers(0, 1, m_sampler.GetAddressOf());
        m_context->DrawIndexedInstanced(gpu.indexCount, 1, 0, 0, 0);
        return;
    }

    ID3D11ShaderResourceView* srvs[2] = { albedo, m_shadowSrv.Get() };
    ID3D11SamplerState* samplers[2] = { m_sampler.Get(), m_shadowSampler.Get() };
    m_context->VSSetShader(m_vertexShader.Get(), nullptr, 0);
    m_context->PSSetShader(m_pixelShader.Get(), nullptr, 0);
    m_context->VSSetConstantBuffers(0, 1, m_constantBuffer.GetAddressOf());
    m_context->PSSetConstantBuffers(0, 1, m_constantBuffer.GetAddressOf());
    m_context->PSSetShaderResources(0, 2, srvs);
    m_context->PSSetSamplers(0, 2, samplers);
    m_context->OMSetBlendState(m_alphaToCoverageState.Get(), nullptr, 0xFFFFFFFFu);
    m_context->DrawIndexedInstanced(gpu.indexCount, 1, 0, 0, 0);
}

Dx11Renderer::ThumbTarget& Dx11Renderer::EnsureThumbTarget(uint32_t key, int size) {
    ThumbTarget& target = m_thumbTargets[key];
    if (target.size == size && target.rtv && target.dsv) {
        return target;
    }
    target = ThumbTarget{};
    target.size = size;

    D3D11_TEXTURE2D_DESC colorDesc = {};
    colorDesc.Width = static_cast<UINT>(size);
    colorDesc.Height = static_cast<UINT>(size);
    colorDesc.MipLevels = 1;
    colorDesc.ArraySize = 1;
    colorDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    colorDesc.SampleDesc.Count = 1;
    colorDesc.Usage = D3D11_USAGE_DEFAULT;
    colorDesc.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
    m_device->CreateTexture2D(&colorDesc, nullptr, target.color.GetAddressOf());
    m_device->CreateRenderTargetView(target.color.Get(), nullptr, target.rtv.GetAddressOf());
    m_device->CreateShaderResourceView(target.color.Get(), nullptr, target.srv.GetAddressOf());

    D3D11_TEXTURE2D_DESC depthDesc = {};
    depthDesc.Width = static_cast<UINT>(size);
    depthDesc.Height = static_cast<UINT>(size);
    depthDesc.MipLevels = 1;
    depthDesc.ArraySize = 1;
    depthDesc.Format = DXGI_FORMAT_D32_FLOAT;
    depthDesc.SampleDesc.Count = 1;
    depthDesc.Usage = D3D11_USAGE_DEFAULT;
    depthDesc.BindFlags = D3D11_BIND_DEPTH_STENCIL;
    m_device->CreateTexture2D(&depthDesc, nullptr, target.depth.GetAddressOf());
    m_device->CreateDepthStencilView(target.depth.Get(), nullptr, target.dsv.GetAddressOf());

    return target;
}

void* Dx11Renderer::RenderThumbnail(uint32_t key, int size, const std::vector<ThumbnailPart>& parts,
                                    const glm::vec3& boundsMin, const glm::vec3& boundsMax,
                                    float yawRadians) {
    if (size <= 0 || parts.empty() || !m_device) {
        return nullptr;
    }
    ThumbTarget& target = EnsureThumbTarget(key, size);
    if (!target.rtv || !target.dsv) {
        return nullptr;
    }

    ComPtr<ID3D11RenderTargetView> savedRtv;
    ComPtr<ID3D11DepthStencilView> savedDsv;
    m_context->OMGetRenderTargets(1, savedRtv.GetAddressOf(), savedDsv.GetAddressOf());
    UINT savedViewportCount = 1;
    D3D11_VIEWPORT savedViewport = {};
    m_context->RSGetViewports(&savedViewportCount, &savedViewport);

    const glm::mat4 savedView = m_view;
    const glm::mat4 savedProjection = m_projection;
    const glm::vec3 savedCameraPos = m_cameraPos;
    const EnvironmentParams savedEnvironment = m_environment;
    const bool savedShadowValid = m_shadowMapValid;

    const glm::vec3 center = (boundsMin + boundsMax) * 0.5f;
    float radius = glm::length(boundsMax - boundsMin) * 0.5f;
    if (radius < 1e-3f) {
        radius = 1.0f;
    }
    const float fovY = glm::radians(35.0f);
    const float distance = radius / std::sin(fovY * 0.5f) * 1.15f;
    const glm::vec3 dir =
        glm::normalize(glm::vec3(std::sin(yawRadians), 0.55f, std::cos(yawRadians)));
    const glm::vec3 eye = center + dir * distance;
    const float farPlane = distance + radius * 2.0f;
    float nearPlane = distance - radius * 2.0f;
    if (nearPlane < 0.01f) {
        nearPlane = 0.01f;
    }
    m_view = glm::lookAtLH(eye, center, glm::vec3(0.0f, 1.0f, 0.0f));
    m_projection = glm::perspectiveLH_ZO(fovY, 1.0f, farPlane, nearPlane);
    m_cameraPos = eye;

    EnvironmentParams env;
    env.sunDirection = glm::normalize(glm::vec3(0.4f, 0.85f, 0.35f));
    env.sunIntensity = 1.0f;
    env.sunColor = glm::vec3(1.0f);
    env.ambientColor = glm::vec3(0.55f);
    env.fogStart = 1.0e6f;
    env.fogEnd = 1.0e6f + 1.0f;
    env.fogEnabled = false;
    m_environment = env;
    m_shadowMapValid = false;
    UpdateModelConstants();

    ID3D11RenderTargetView* rtv = target.rtv.Get();
    m_context->OMSetRenderTargets(1, &rtv, target.dsv.Get());
    D3D11_VIEWPORT viewport = {};
    viewport.Width = static_cast<float>(size);
    viewport.Height = static_cast<float>(size);
    viewport.MinDepth = 0.0f;
    viewport.MaxDepth = 1.0f;
    m_context->RSSetViewports(1, &viewport);
    const float clearColor[4] = { 0.11f, 0.12f, 0.14f, 1.0f };
    m_context->ClearRenderTargetView(rtv, clearColor);
    m_context->ClearDepthStencilView(target.dsv.Get(), D3D11_CLEAR_DEPTH, 0.0f, 0);
    m_context->OMSetDepthStencilState(m_depthState.Get(), 0);
    m_context->RSSetState(m_rasterizerState.Get());
    m_context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

    const glm::mat4 world(1.0f);
    for (const ThumbnailPart& part : parts) {
        DrawMesh(part.mesh, part.texture, world);
    }

    m_view = savedView;
    m_projection = savedProjection;
    m_cameraPos = savedCameraPos;
    m_environment = savedEnvironment;
    m_shadowMapValid = savedShadowValid;
    UpdateModelConstants();

    ID3D11RenderTargetView* restoreRtv = savedRtv.Get();
    m_context->OMSetRenderTargets(1, &restoreRtv, savedDsv.Get());
    if (savedViewportCount > 0) {
        m_context->RSSetViewports(1, &savedViewport);
    }

    return target.srv.Get();
}

void Dx11Renderer::DrawTerrainTile(MeshHandle mesh, const std::array<TextureHandle, 8>& detail,
                                   const std::array<float, 8>& tileSizes,
                                   const std::array<TextureHandle, 8>& alpha,
                                   TextureHandle lightmap) {
    if (mesh == kInvalidMesh || mesh >= m_meshes.size()) {
        return;
    }
    const GpuMesh& gpu = m_meshes[mesh];

    if (m_shadowPass) {
        const UINT shadowStride = sizeof(TerrainVertex);
        const UINT shadowOffset = 0;
        m_context->IASetInputLayout(m_terrainLayout.Get());
        m_context->VSSetShader(m_terrainShadowVS.Get(), nullptr, 0);
        m_context->PSSetShader(nullptr, nullptr, 0);
        m_context->VSSetConstantBuffers(0, 1, m_shadowConstantBuffer.GetAddressOf());
        m_context->IASetVertexBuffers(0, 1, gpu.vertexBuffer.GetAddressOf(), &shadowStride,
                                      &shadowOffset);
        m_context->IASetIndexBuffer(gpu.indexBuffer.Get(), DXGI_FORMAT_R32_UINT, 0);
        m_context->DrawIndexed(gpu.indexCount, 0, 0);
        return;
    }

    TerrainConstants constants;
    constants.mvp = m_projection * m_view;
    constants.lightViewProj = m_lightViewProj;
    ID3D11ShaderResourceView* packedDetail[8];
    ID3D11ShaderResourceView* packedAlpha[8];
    int layerCount = 0;
    for (int i = 0; i < 8; ++i) {
        const bool detailValid = detail[i] != kInvalidTexture && detail[i] < m_textures.size();
        const bool alphaValid = alpha[i] != kInvalidTexture && alpha[i] < m_textures.size();
        if (!detailValid && !alphaValid) {
            continue;
        }
        packedDetail[layerCount] = detailValid ? m_textures[detail[i]].Get() : m_whiteTexture.Get();
        packedAlpha[layerCount] =
            alphaValid ? m_textures[alpha[i]].Get() : m_transparentTexture.Get();
        constants.tileSizes[layerCount / 4][layerCount % 4] =
            tileSizes[i] > 0.0f ? tileSizes[i] : 1.0f;
        ++layerCount;
    }
    for (int i = layerCount; i < 8; ++i) {
        packedDetail[i] = m_whiteTexture.Get();
        packedAlpha[i] = m_transparentTexture.Get();
        constants.tileSizes[i / 4][i % 4] = 1.0f;
    }
    constants.debugMode = glm::vec4(static_cast<float>(m_terrainDebug),
                                    static_cast<float>(layerCount),
                                    m_shadowMapValid ? 1.0f : 0.0f, 0.0f);
    constants.cameraPos = glm::vec4(m_cameraPos, 1.0f);
    constants.sunDir = glm::vec4(m_environment.sunDirection, m_environment.sunIntensity);
    constants.sunColor = glm::vec4(m_environment.sunColor, 1.0f);
    constants.ambientColor = glm::vec4(m_environment.ambientColor, 1.0f);
    constants.fogColor = glm::vec4(m_environment.fogColor, 1.0f);
    constants.fogParams = glm::vec4(m_environment.fogStart, m_environment.fogEnd,
                                    m_environment.shadowFloor,
                                    LowSunFactor(glm::normalize(m_environment.sunDirection),
                                                 m_environment.sunIntensity));
    constants.clipPlane = m_reflectionPass ? glm::vec4(0.0f, 1.0f, 0.0f, -m_reflectionWaterHeight)
                                           : glm::vec4(0.0f);

    D3D11_MAPPED_SUBRESOURCE mapped = {};
    if (SUCCEEDED(m_context->Map(m_terrainConstantBuffer.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
        std::memcpy(mapped.pData, &constants, sizeof(constants));
        m_context->Unmap(m_terrainConstantBuffer.Get(), 0);
    }

    ID3D11ShaderResourceView* srvs[18] = {};
    for (int i = 0; i < 8; ++i) {
        srvs[i] = packedDetail[i];
        srvs[8 + i] = packedAlpha[i];
    }
    srvs[16] = (lightmap == kInvalidTexture || lightmap >= m_textures.size())
                   ? m_whiteTexture.Get()
                   : m_textures[lightmap].Get();
    srvs[17] = m_shadowSrv.Get();

    m_context->IASetInputLayout(m_terrainLayout.Get());
    m_context->VSSetShader(m_terrainVS.Get(), nullptr, 0);
    m_context->PSSetShader(m_terrainPS.Get(), nullptr, 0);
    m_context->VSSetConstantBuffers(0, 1, m_terrainConstantBuffer.GetAddressOf());
    m_context->PSSetConstantBuffers(0, 1, m_terrainConstantBuffer.GetAddressOf());
    m_context->PSSetShaderResources(0, 18, srvs);
    ID3D11SamplerState* samplers[3] = { m_sampler.Get(), m_clampSampler.Get(),
                                        m_shadowSampler.Get() };
    m_context->PSSetSamplers(0, 3, samplers);

    const UINT stride = sizeof(TerrainVertex);
    const UINT offset = 0;
    m_context->IASetVertexBuffers(0, 1, gpu.vertexBuffer.GetAddressOf(), &stride, &offset);
    m_context->IASetIndexBuffer(gpu.indexBuffer.Get(), DXGI_FORMAT_R32_UINT, 0);
    m_context->DrawIndexed(gpu.indexCount, 0, 0);
}

void Dx11Renderer::EndFrame() {
    RunPostProcess();
    GpuMark("post");

    const int parity = m_gpuFrameParity;
    if (m_gpuDisjoint[parity]) {
        m_context->End(m_gpuDisjoint[parity].Get());
        m_gpuFrameStarted[parity] = true;
    }
    const int other = 1 - parity;
    if (m_gpuFrameStarted[other]) {
        ResolveGpuTimings(other);
    }
    m_gpuFrameParity = other;

    if (m_imguiInitialized) {
        ImGui_ImplDX11_RenderDrawData(ImGui::GetDrawData());
    }
    static const char* const capUi = std::getenv("SHAIYA_CAPTURE_UI");
    if (capUi != nullptr) {
        static int uiFrame = 0;
        if (++uiFrame == 6) {
            ComPtr<ID3D11Texture2D> bb;
            if (SUCCEEDED(m_swapChain->GetBuffer(0, IID_PPV_ARGS(bb.GetAddressOf())))) {
                const std::wstring w(capUi, capUi + std::strlen(capUi));
                DirectX::SaveWICTextureToFile(m_context.Get(), bb.Get(), GUID_ContainerFormatPng,
                                              w.c_str());
            }
            ExitProcess(0);
        }
    }
    const UINT presentFlags = (!m_vsync && m_allowTearing) ? DXGI_PRESENT_ALLOW_TEARING : 0;
    m_swapChain->Present(m_vsync ? 1 : 0, presentFlags);
}

void Dx11Renderer::CaptureToFile(const wchar_t* path) {
    RunPostProcess();

    ComPtr<ID3D11Texture2D> backBuffer;
    if (FAILED(m_swapChain->GetBuffer(0, IID_PPV_ARGS(backBuffer.GetAddressOf())))) {
        return;
    }

    const HRESULT hr = DirectX::SaveWICTextureToFile(m_context.Get(), backBuffer.Get(),
                                                     GUID_ContainerFormatPng, path);
    if (FAILED(hr)) {
        LogError("CaptureToFile failed");
    }
}

void Dx11Renderer::Resize(int width, int height) {
    if (width <= 0 || height <= 0) {
        return;
    }
    if (width == m_width && height == m_height) {
        return;
    }

    m_width = width;
    m_height = height;

    ReleaseBackBufferTargets();
    ReleaseOffscreenTargets();
    ThrowIfFailed(
        m_swapChain->ResizeBuffers(0, static_cast<UINT>(width), static_cast<UINT>(height),
                                   DXGI_FORMAT_UNKNOWN, m_swapFlags),
        "ResizeBuffers");
    CreateBackBufferTargets();
    CreateOffscreenTargets();
}

void Dx11Renderer::SetSampleCount(int count) {
    UINT requested = count <= 1 ? 1u : (count >= 4 ? 4u : 2u);
    if (requested == m_sampleCount) {
        return;
    }
    m_sampleCount = requested;
    ReleaseOffscreenTargets();
    CreateOffscreenTargets();
}

}
