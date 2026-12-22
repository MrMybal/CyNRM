// Copyright (c) 2026 CyNRM Contributors
// SPDX-License-Identifier: MIT
//
// Public Slang module for CyNRM (Cy Neural Raymarching).
// External renderers (e.g. Cyveyl) can `import cynrm;` to share the exact
// OccupancyMajorantGrid3D DDA accelerator, Beer-Lambert volumetric integration,
// Henyey-Greenstein phase function, and Over-Relaxed Sphere Tracing routines.

module cynrm;

import cynnl;

public static const uint CYNRM_FLAG_EMPTY_SPACE_SKIP = 1u << 0;
public static const uint CYNRM_FLAG_JITTER           = 1u << 1;
public static const uint CYNRM_FLAG_OVER_RELAX       = 1u << 2;
public static const uint CYNRM_FLAG_HAS_SCENE_DEPTH  = 1u << 3;
public static const uint CYNRM_FLAG_HAS_HISTORY      = 1u << 4;
public static const uint CYNRM_FLAG_DYNAMIC_LIGHT    = 1u << 5; // the light is computed, the baked radiance ignored

// Nodes per axis of the light grid, mirrors cynrm::kLightGridDim.
public static const uint CYNRM_LIGHT_GRID_DIM = 32u;

public static const float CYNRM_PI = 3.14159265358979323846;

// 576-byte unified raymarch parameter block (identical layout in std430 and scalar).
// Mirrored in C++ by cynrm::vk::GpuRaymarchParams (static_assert(sizeof == 576)).
public struct CynrmRaymarchParams {
    public CynnlInlineEvalDesc inlineDesc;   // 128 bytes [0..127]
    public CynnlInlineAddresses inlineAddrs; //  88 bytes [128..215]
    public uint width;                       // [216] working dispatch width
    public uint height;                      // [220] working dispatch height
    public uint fullWidth;                   // [224] full output width
    public uint fullHeight;                  // [228] full output height
    public uint occDimX;                     // [232]
    public uint occDimY;                     // [236]
    public uint occDimZ;                     // [240]
    public uint occMode;                     // [244] 0 = Volumetric, 1 = Surface
    public float occMaxScale;                // [248]
    public uint flags;                       // [252] CYNRM_FLAG_*
    public float4 camOriginNear;             // [256] xyz = origin, w = nearPlane
    public float4 camForwardFar;             // [272] xyz = forward, w = farPlane
    public float4 camRightTan;               // [288] xyz = right, w = tanHalfFovY
    public float4 camUpAspect;               // [304] xyz = up, w = aspect
    public float4 aabbMinStyle;              // [320] xyz = aabb.minBounds, w = style (0=Cloud, 1=SmokeFire)
    public float4 aabbMaxViewDep;            // [336] xyz = aabb.maxBounds, w = viewDependent (0 or 1)
    // The sun colour, the ambient colour and the powder strength only have an effect with
    // CYNRM_FLAG_DYNAMIC_LIGHT: otherwise the light is in the radiance of the network.
    public float4 volScaleParams;            // [352] x=densityScale, y=radianceScale, z=emissionStrength, w=powderStrength
    public float4 volAlbedoPhaseG1;          // [368] xyz = albedo, w = phaseG1
    public float4 volSunDirPhaseG2;          // [384] xyz = sunDir (unit length), w = phaseG2
    public float4 volSunColorBlend;          // [400] xyz = sunColor, w = phaseBlend
    public float4 volAmbientSdfScale;        // [416] xyz = ambientColor, w = sdfScale
    public float4 surfParams;                // [432] x=overRelaxOmega, y=hitEpsilon, z=normalEps, w=transmittanceThreshold
    public uint maxSteps;                    // [448] Mode 1: most network evaluations of one ray
    public uint surfaceMaxSteps;             // [452] Mode 2 max sphere trace steps
    public uint bisectionSteps;              // [456] Mode 2 refinement iterations
    public uint frameIndex;                  // [460]
    public float minStepSize;                // [464] world units, 0 = no bound
    public float maxStepSize;                // [468] world units, 0 = no bound
    public float temporalAlpha;              // [472]
    public float bilateralDepthSigma;        // [476]
    public float4 bgHorizonScale;            // [480] xyz = backgroundHorizon, w = resolutionScale (1, 2, 4)
    public float4 bgZenithPad;               // [496] xyz = backgroundColor, w = 0
    public float4 prevViewProjCol0;          // [512]
    public float4 prevViewProjCol1;          // [528]
    public float4 prevViewProjCol2;          // [544]
    public float4 prevViewProjCol3;          // [560]
};

public struct CynrmRay {
    public float3 origin;
    public float3 dir;
};

public CynrmRay cynrmGenerateRay(CynrmRaymarchParams p, float uvX, float uvY) {
    float ndcX = uvX * 2.0 - 1.0;
    float ndcY = 1.0 - uvY * 2.0;
    float3 d = p.camForwardFar.xyz
             + p.camRightTan.xyz * (ndcX * p.camRightTan.w * p.camUpAspect.w)
             + p.camUpAspect.xyz * (ndcY * p.camRightTan.w);
    CynrmRay r;
    r.origin = p.camOriginNear.xyz;
    r.dir = normalize(d);
    return r;
}

public bool cynrmIntersectRayAabb(CynrmRay ray, float3 boxMin, float3 boxMax,
                                  float tMin, float tMax,
                                  out float outT0, out float outT1) {
    float t0 = tMin;
    float t1 = tMax;
    for (int axis = 0; axis < 3; ++axis) {
        float d = ray.dir[axis];
        float o = ray.origin[axis];
        if (abs(d) < 1e-9) {
            if (o < boxMin[axis] || o > boxMax[axis]) {
                outT0 = 0.0;
                outT1 = 0.0;
                return false;
            }
            continue;
        }
        float invD = 1.0 / d;
        float ta = (boxMin[axis] - o) * invD;
        float tb = (boxMax[axis] - o) * invD;
        if (ta > tb) {
            float tmp = ta;
            ta = tb;
            tb = tmp;
        }
        t0 = max(t0, ta);
        t1 = min(t1, tb);
        if (t0 > t1) {
            outT0 = 0.0;
            outT1 = 0.0;
            return false;
        }
    }
    outT0 = t0;
    outT1 = t1;
    return outT1 > outT0;
}

public float cynrmInterleavedGradientNoise(uint2 px, uint frameIndex) {
    float ign = frac(52.9829189 * frac(0.06711056 * float(px.x) + 0.00583715 * float(px.y)));
    return frac(ign + 0.6180339887498949 * float(frameIndex & 63u));
}

public float cynrmHenyeyGreenstein(float cosTheta, float g) {
    float g2 = g * g;
    float denom = max(1.0 + g2 - 2.0 * g * cosTheta, 1e-4);
    return (1.0 - g2) / (4.0 * CYNRM_PI * denom * sqrt(denom));
}

public float cynrmDualLobePhase(float cosTheta, float g1, float g2, float blend) {
    return cynrmHenyeyGreenstein(cosTheta, g1) * blend
         + cynrmHenyeyGreenstein(cosTheta, g2) * (1.0 - blend);
}

public float3 cynrmEvalSkyBackground(float3 rayDir, CynrmRaymarchParams p) {
    float t = clamp(rayDir.y * 0.5 + 0.5, 0.0, 1.0);
    return lerp(p.bgHorizonScale.xyz, p.bgZenithPad.xyz, pow(t, 0.65));
}

// Mode 1 step length of a ray that crosses the box over `segmentLength`: maxSteps steps always cover
// the segment. Mirrors cynrm::volumetricStepSize() (minStep / maxStep: world units, 0 = no bound).
public float cynrmVolumetricStepSize(float boxDiagonal, float segmentLength, uint maxSteps,
                                     float minStep, float maxStep) {
    float budget = float(max(maxSteps, 1u));
    float step = boxDiagonal / budget;
    if (minStep > 0.0) {
        step = max(step, minStep);
    }
    if (maxStep > 0.0) {
        step = min(step, maxStep);
    }
    return max(step, segmentLength / budget);
}

// Loads the byte of one cell from a packed grid: cynrm::OccupancyMajorantGrid3D::skipDistances() in the
// buffers of VkNrmSession (0 = the cell must be marched).
public uint cynrmLoadOccRaw(ByteAddressBuffer occBuf, uint3 dims, uint3 cell) {
    uint idx = (cell.z * dims.y + cell.y) * dims.x + cell.x;
    uint word = occBuf.Load((idx >> 2u) * 4u);
    return (word >> ((idx & 3u) * 8u)) & 0xFFu;
}

// Traversal of a grid of skip distances, mirrors cynrm::OccupancyMajorantGrid3D::traverseDda(). A cell of
// skip distance n > 0 is left together with all the cells less than n cells away, in one step.
public struct CynrmDda {
    int3 dims;
    int3 cell;
    int3 stepDir;
    float3 tMax;   // ray distance of the next cell boundary on each axis
    float3 tDelta; // ray distance between two boundaries of one axis
    float tCurr;
    float tEnd;
    uint guard;

    // [t0, t1]: segment of the ray inside the box.
    public static CynrmDda begin(CynrmRay ray, float3 boxMin, float3 boxMax, uint3 gridDims, float t0, float t1) {
        CynrmDda d;
        d.dims = int3(gridDims);
        d.stepDir = int3(0);
        d.tMax = float3(1e30);
        d.tDelta = float3(1e30);
        d.tCurr = t0;
        d.tEnd = t1;
        d.guard = gridDims.x + gridDims.y + gridDims.z + 8u;

        float3 cellSize = max(boxMax - boxMin, float3(1e-8)) / float3(gridDims);
        float3 g = (ray.origin + ray.dir * t0 - boxMin) / max(cellSize, float3(1e-8));
        d.cell = clamp(int3(floor(g)), int3(0), d.dims - int3(1));
        for (int axis = 0; axis < 3; ++axis) {
            float dir = ray.dir[axis];
            if (abs(dir) > 1e-9) {
                d.stepDir[axis] = dir > 0.0 ? 1 : -1;
                float boundary = boxMin[axis] + float(d.cell[axis] + (dir > 0.0 ? 1 : 0)) * cellSize[axis];
                d.tMax[axis] = (boundary - ray.origin[axis]) / dir;
                d.tDelta[axis] = cellSize[axis] / abs(dir);
            }
        }
        return d;
    }

    // Moves to the next cell that must be marched. False: none left on the segment.
    [mutating]
    public bool next(ByteAddressBuffer skipGrid, out float segStart, out float segEnd) {
        segStart = tEnd;
        segEnd = tEnd;
        while (guard > 0u) {
            if (tCurr >= tEnd - 1e-7 || any(cell < int3(0)) || any(cell >= dims)) {
                guard = 0u;
                break;
            }
            guard -= 1u;
            uint skip = cynrmLoadOccRaw(skipGrid, uint3(dims), uint3(cell));
            float reach = float(max(skip, 1u));
            float3 tLeave = tMax + (reach - 1.0) * tDelta;
            float tNext = min(min(tLeave.x, tLeave.y), min(tLeave.z, tEnd));
            float3 k = clamp(floor((float3(tNext) - tMax) / tDelta) + 1.0, float3(0.0), float3(reach));
            cell += stepDir * int3(k);
            tMax += k * tDelta;

            float tEnter = tCurr;
            tCurr = max(tCurr, tNext);
            if (skip == 0u && tNext > tEnter) {
                segStart = tEnter;
                segEnd = tNext;
                return true;
            }
        }
        return false;
    }

    // Same as next(), but cells to march that follow each other make one segment.
    [mutating]
    public bool nextRun(ByteAddressBuffer skipGrid, out float segStart, out float segEnd) {
        if (!next(skipGrid, segStart, segEnd)) {
            return false;
        }
        while (guard > 0u && tCurr < tEnd - 1e-7 && all(cell >= int3(0)) && all(cell < dims) &&
               cynrmLoadOccRaw(skipGrid, uint3(dims), uint3(cell)) == 0u) {
            float cellStart;
            float cellEnd;
            if (!next(skipGrid, cellStart, cellEnd)) {
                break;
            }
            segEnd = cellEnd;
        }
        return true;
    }
};

public float3 cynrmWorldToNorm(float3 worldPos, float3 boxMin, float3 boxMax) {
    float3 ext = max(boxMax - boxMin, float3(1e-8));
    return clamp((worldPos - boxMin) / ext, float3(0.0), float3(1.0));
}

// Trilinear read of a light grid at the normalized position `u`, mirrors cynrm::sampleLightGrid().
public float cynrmSampleLightGrid(StructuredBuffer<float> grid, float3 u) {
    float3 g = clamp(u, float3(0.0), float3(1.0)) * float(CYNRM_LIGHT_GRID_DIM - 1u);
    uint3 c = min(uint3(g), uint3(CYNRM_LIGHT_GRID_DIM - 2u));
    float3 f = g - float3(c);
    uint i = (c.z * CYNRM_LIGHT_GRID_DIM + c.y) * CYNRM_LIGHT_GRID_DIM + c.x;
    uint dy = CYNRM_LIGHT_GRID_DIM;
    uint dz = CYNRM_LIGHT_GRID_DIM * CYNRM_LIGHT_GRID_DIM;
    float4 a = float4(grid[i], grid[i + dy], grid[i + dz], grid[i + dz + dy]);
    float4 b = float4(grid[i + 1u], grid[i + dy + 1u], grid[i + dz + 1u], grid[i + dz + dy + 1u]);
    float4 x = lerp(a, b, f.x);
    float2 y = lerp(x.xz, x.yw, f.y);
    return lerp(y.x, y.y, f.z);
}

// Radiance scattered towards the viewer, mirrors cynrm::scatteredLight().
public float3 cynrmScatteredLight(CynrmRaymarchParams p, float opticalDepth, float density, float height) {
    float ms = 0.0;
    float a = 1.0;
    float b = 1.0;
    for (int oct = 0; oct < 4; ++oct) {
        ms += a * exp(-opticalDepth * b);
        a *= 0.52;
        b *= 0.48;
    }
    ms *= 0.58;
    float powder = 1.0 - p.volScaleParams.w * exp(-opticalDepth * 2.2);
    float heightGrad = clamp((height * 2.0 - 1.0 + 0.55) / 1.15, 0.15, 1.0);
    return p.volSunColorBlend.xyz * (ms * powder)
         + p.volAmbientSdfScale.xyz * ((0.45 + 0.55 * heightGrad) * exp(-density * 0.65));
}

public float4 cynrmMulPrevViewProj(CynrmRaymarchParams p, float4 v) {
    return p.prevViewProjCol0 * v.x
         + p.prevViewProjCol1 * v.y
         + p.prevViewProjCol2 * v.z
         + p.prevViewProjCol3 * v.w;
}

// Sub-pixel jitter offset for Half/Quarter resolution tracing (deterministic per frame).
public float2 cynrmResolutionSubpixelOffset(uint resScale, uint frameIndex) {
    if (resScale <= 1u) {
        return float2(0.5, 0.5);
    }
    if (resScale == 2u) {
        uint idx = frameIndex & 3u;
        // 2x2 Bayer order: (0,0), (1,1), (1,0), (0,1)
        const float2 offsets[4] = {
            float2(0.25, 0.25),
            float2(0.75, 0.75),
            float2(0.75, 0.25),
            float2(0.25, 0.75)
        };
        return offsets[idx];
    }
    // 4x4 stratified offset
    uint idx = frameIndex & 15u;
    uint ox = (idx * 5u) & 3u;
    uint oy = ((idx >> 2u) ^ ox) & 3u;
    return float2((float(ox) + 0.5) * 0.25, (float(oy) + 0.5) * 0.25);
}
