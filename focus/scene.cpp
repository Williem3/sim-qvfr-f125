#include "scene.h"

#include <cmath>
#include <cstdio>
#include <cstring>

namespace f1f {
namespace {

struct M4 {
    double m[4][4];
};

// SceneView offsets (bytes, relative to the view's base).
enum : uint32_t {
    kVP = 0,
    kVPnj = 64,
    kVP01 = 128,
    kVPSS = 192,
    kVPSSnj = 256,
    kPSSnj = 320,
    kInvVP = 384,
    kProj = 576,
    kProjNj = 640,
    kInvProj = 704,
    kInvProjNj = 768,
    kTanFovY = 932,
    kCamToTL = 944,
    kTLtoTR = 960,
    kTLtoBL = 976,
    kCamToC = 992,
    kCtoR = 1008,
    kCtoT = 1024,
    kTLvs = 1040,
    kTLtoTRvsX = 1048,
    kTLtoBLvsY = 1052,
    kCvs = 1056,
    kCtoRvsX = 1064,
    kCtoTvsY = 1068,
    kTLvsNj = 1088,
    kTLtoTRvsXNj = 1096,
    kTLtoBLvsYNj = 1100,
    kCvsNj = 1104,
    kCtoRvsXNj = 1112,
    kCtoTvsYNj = 1116,
    kCtoRNj = 1120,
    kCamToCNj = 1136,
    kCtoTNj = 1152,
    kInvProjFp16 = 1200,
    kViewSize = 1264
};

M4 load(const uint8_t* b, uint32_t off) {
    float f[16];
    std::memcpy(f, b + off, 64);
    M4 r;
    for (int i = 0; i < 16; ++i) r.m[i / 4][i % 4] = f[i];
    return r;
}
void store(uint8_t* b, uint32_t off, const M4& a) {
    float f[16];
    for (int i = 0; i < 16; ++i) f[i] = static_cast<float>(a.m[i / 4][i % 4]);
    std::memcpy(b + off, f, 64);
}
M4 mul(const M4& a, const M4& b) {
    M4 r{};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            for (int k = 0; k < 4; ++k) r.m[i][j] += a.m[i][k] * b.m[k][j];
    return r;
}
M4 add(const M4& a, const M4& b, double s = 1.0) {
    M4 r;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) r.m[i][j] = a.m[i][j] + s * b.m[i][j];
    return r;
}
bool inverse(const M4& in, M4& out) {
    double a[4][8];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 8; ++j) a[i][j] = j < 4 ? in.m[i][j] : (j - 4 == i ? 1.0 : 0.0);
    for (int c = 0; c < 4; ++c) {
        int p = c;
        for (int r = c + 1; r < 4; ++r)
            if (std::fabs(a[r][c]) > std::fabs(a[p][c])) p = r;
        if (std::fabs(a[p][c]) < 1e-300) return false;
        if (p != c)
            for (int j = 0; j < 8; ++j) std::swap(a[p][j], a[c][j]);
        const double d = a[c][c];
        for (int j = 0; j < 8; ++j) a[c][j] /= d;
        for (int r = 0; r < 4; ++r)
            if (r != c) {
                const double f = a[r][c];
                for (int j = 0; j < 8; ++j) a[r][j] -= f * a[c][j];
            }
    }
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) out.m[i][j] = a[i][j + 4];
    return true;
}
// Relative difference (max abs / max abs of b).
double rel(const M4& a, const M4& b) {
    double d = 0, s = 1e-30;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            d = std::fmax(d, std::fabs(a.m[i][j] - b.m[i][j]));
            s = std::fmax(s, std::fabs(b.m[i][j]));
        }
    return d / s;
}
// Row vectors (v * M), the layout F1 25 uses: clip columns 0 (x), 1 (y), 3 (w).
M4 narrow(const M4& a, const SceneNarrow& n) {
    M4 r = a;
    for (int i = 0; i < 4; ++i) {
        r.m[i][0] = n.zoom * (a.m[i][0] - n.cx * a.m[i][3]);
        r.m[i][1] = n.zy() * (a.m[i][1] - n.cy * a.m[i][3]);
    }
    return r;
}

struct V3 {
    double x, y, z;
};
V3 ld3(const uint8_t* b, uint32_t off) {
    float f[3];
    std::memcpy(f, b + off, 12);
    return {f[0], f[1], f[2]};
}
void st3(uint8_t* b, uint32_t off, const V3& v) {
    const float f[3] = {float(v.x), float(v.y), float(v.z)};
    std::memcpy(b + off, f, 12);
}
double ld1(const uint8_t* b, uint32_t off) {
    float f;
    std::memcpy(&f, b + off, 4);
    return f;
}
void st1(uint8_t* b, uint32_t off, double v) {
    const float f = float(v);
    std::memcpy(b + off, &f, 4);
}
V3 operator+(V3 a, V3 b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
V3 operator-(V3 a, V3 b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
V3 operator*(V3 a, double s) {
    return {a.x * s, a.y * s, a.z * s};
}
double len(V3 a) {
    return std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z);
}

uint16_t to_half(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t s = (x >> 16) & 0x8000;
    int e = int((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffff;
    if (e <= 0) return uint16_t(s);
    if (e >= 31) return uint16_t(s | 0x7c00);
    const uint32_t h = s | (uint32_t(e) << 10) | (m >> 13);
    return uint16_t(h + ((m >> 12) & 1));
}
float from_half(uint16_t h) {
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    float v = e == 0 ? std::ldexp(float(m), -24) : std::ldexp(float(m | 1024), int(e) - 25);
    return s ? -v : v;
}

}  // namespace

bool narrow_scene_view(uint8_t* b, uint32_t base, const SceneNarrow& n, std::string* report) {
    char line[768];
    const M4 vp = load(b, base + kVP), vpnj = load(b, base + kVPnj), proj = load(b, base + kProj),
             projnj = load(b, base + kProjNj);
    M4 ivp, iproj, ivpnj, iprojnj;
    if (!inverse(vp, ivp) || !inverse(proj, iproj) || !inverse(vpnj, ivpnj) || !inverse(projnj, iprojnj)) return false;
    // Self-checks on the game's own values: which forward matrix each stored inverse belongs to.
    const M4 sInvVP = load(b, base + kInvVP), sInvP = load(b, base + kInvProj), sInvPnj = load(b, base + kInvProjNj);
    const double cIvp = rel(sInvVP, ivp), cIvpNj = rel(sInvVP, ivpnj), cIp = rel(sInvP, iproj),
                 cIpNj = rel(sInvP, iprojnj), cIpnjNj = rel(sInvPnj, iprojnj);
    const bool invVPisNj = cIvpNj < cIvp, invPisNj = cIpNj < cIp;

    // Forward matrices.
    const M4 vp2 = add(narrow(vpnj, n), add(vp, vpnj, -1.0));
    const M4 proj2 = add(narrow(projnj, n), add(proj, projnj, -1.0));
    const M4 tv = mul(vp2, ivp), tp = mul(proj2, iproj);  // X' = vp' * inv(vp) * X
    const M4 vpnj2 = mul(tv, vpnj), projnj2 = mul(tp, projnj);
    store(b, base + kVP, vp2);
    store(b, base + kProj, proj2);
    for (uint32_t off : {uint32_t(kVPnj), uint32_t(kVP01), uint32_t(kVPSS), uint32_t(kVPSSnj)})
        store(b, base + off, mul(tv, load(b, base + off)));
    for (uint32_t off : {uint32_t(kProjNj), uint32_t(kPSSnj)}) store(b, base + off, mul(tp, load(b, base + off)));
    // Inverses.
    M4 i1, i2, i3;
    inverse(invVPisNj ? vpnj2 : vp2, i1);
    inverse(invPisNj ? projnj2 : proj2, i2);
    inverse(projnj2, i3);
    store(b, base + kInvVP, i1);
    store(b, base + kInvProj, i2);
    store(b, base + kInvProjNj, i3);
    // fp16 copy of invProjection: rows of 4 halves (checked against the f32 one first).
    double cFp16 = 0;
    {
        uint16_t h[16];
        std::memcpy(h, b + base + kInvProjFp16, 32);
        for (int i = 0; i < 16; ++i)
            cFp16 = std::fmax(
                cFp16, std::fabs(from_half(h[i]) - sInvP.m[i / 4][i % 4]) / (1e-3 + std::fabs(sInvP.m[i / 4][i % 4])));
        if (cFp16 < 0.01) {
            for (int i = 0; i < 16; ++i) h[i] = to_half(float(i2.m[i / 4][i % 4]));
            std::memcpy(b + base + kInvProjFp16, h, 32);
        }
    }
    // Rays at z = -1, world space: centre C, per-NDC spans R (x) and T (y); NJ = without jitter.
    const V3 C = ld3(b, base + kCamToC), R = ld3(b, base + kCtoR), T = ld3(b, base + kCtoT);
    const V3 Cn = ld3(b, base + kCamToCNj), Rn = ld3(b, base + kCtoRNj), Tn = ld3(b, base + kCtoTNj);
    const V3 TL = ld3(b, base + kCamToTL), TLR = ld3(b, base + kTLtoTR), TLB = ld3(b, base + kTLtoBL);
    const double cTL = len(TL - (C - R + T)) / len(TL), cTLR = len(TLR - R * 2) / len(TLR),
                 cTLB = len(TLB + T * 2) / len(TLB);
    const double z = n.zoom, zy = n.zy();
    const V3 Cn2 = Cn + Rn * n.cx + Tn * n.cy, Rn2 = Rn * (1 / z), Tn2 = Tn * (1 / zy);
    // the jitter (C - Cn, in the image plane) shrinks with each axis's zoom
    const V3 dC = C - Cn;
    const double rr = R.x * R.x + R.y * R.y + R.z * R.z, tt = T.x * T.x + T.y * T.y + T.z * T.z;
    const double jx = rr > 0 ? (dC.x * R.x + dC.y * R.y + dC.z * R.z) / rr : 0,
                 jy = tt > 0 ? (dC.x * T.x + dC.y * T.y + dC.z * T.z) / tt : 0;
    const V3 C2 = z == zy ? Cn2 + dC * (1 / z) : Cn2 + R * (jx / z) + T * (jy / zy), R2 = R * (1 / z),
             T2 = T * (1 / zy);
    st3(b, base + kCamToCNj, Cn2);
    st3(b, base + kCtoRNj, Rn2);
    st3(b, base + kCtoTNj, Tn2);
    st3(b, base + kCamToC, C2);
    st3(b, base + kCtoR, R2);
    st3(b, base + kCtoT, T2);
    st3(b, base + kCamToTL, C2 - R2 + T2);
    st3(b, base + kTLtoTR, TLR * (1 / z));
    st3(b, base + kTLtoBL, TLB * (1 / zy));
    // View space (x, y at z = -1).
    struct Vs {
        uint32_t tl, tlr, tlb, c, cr, ct;
    };
    double cVs = 0;
    for (const Vs& v : {Vs{kTLvs, kTLtoTRvsX, kTLtoBLvsY, kCvs, kCtoRvsX, kCtoTvsY},
                        Vs{kTLvsNj, kTLtoTRvsXNj, kTLtoBLvsYNj, kCvsNj, kCtoRvsXNj, kCtoTvsYNj}}) {
        const double cxv = ld1(b, base + v.c), cyv = ld1(b, base + v.c + 4), rx = ld1(b, base + v.cr),
                     ty = ld1(b, base + v.ct);
        const double tlx = ld1(b, base + v.tl), tly = ld1(b, base + v.tl + 4);
        cVs = std::fmax(
            cVs, std::fabs(tlx - (cxv - rx)) + std::fabs(tly - (cyv + ty)) + std::fabs(ld1(b, base + v.tlr) - 2 * rx));
    }
    {
        const double cxn = ld1(b, base + kCvsNj), cyn = ld1(b, base + kCvsNj + 4), rxn = ld1(b, base + kCtoRvsXNj),
                     tyn = ld1(b, base + kCtoTvsYNj);
        const double cxj = ld1(b, base + kCvs), cyj = ld1(b, base + kCvs + 4), rxj = ld1(b, base + kCtoRvsX),
                     tyj = ld1(b, base + kCtoTvsY);
        const double cxn2 = cxn + n.cx * rxn, cyn2 = cyn + n.cy * tyn, rxn2 = rxn / z, tyn2 = tyn / zy;
        const double cxj2 = cxn2 + (cxj - cxn) / z, cyj2 = cyn2 + (cyj - cyn) / zy, rxj2 = rxj / z, tyj2 = tyj / zy;
        auto put = [&](const Vs& v, double cx2, double cy2, double rx2, double ty2) {
            st1(b, base + v.c, cx2);
            st1(b, base + v.c + 4, cy2);
            st1(b, base + v.cr, rx2);
            st1(b, base + v.ct, ty2);
            st1(b, base + v.tl, cx2 - rx2);
            st1(b, base + v.tl + 4, cy2 + ty2);
            st1(b, base + v.tlr, ld1(b, base + v.tlr) / z);
            st1(b, base + v.tlb, ld1(b, base + v.tlb) / zy);
        };
        put(Vs{kTLvs, kTLtoTRvsX, kTLtoBLvsY, kCvs, kCtoRvsX, kCtoTvsY}, cxj2, cyj2, rxj2, tyj2);
        put(Vs{kTLvsNj, kTLtoTRvsXNj, kTLtoBLvsYNj, kCvsNj, kCtoRvsXNj, kCtoTvsYNj}, cxn2, cyn2, rxn2, tyn2);
    }
    st1(b, base + kTanFovY, ld1(b, base + kTanFovY) / zy);
    if (report) {
        std::snprintf(line, sizeof(line),
                      "view@%u: invVP~inv(vp) %.2e ~inv(vp_nj) %.2e | invP~inv(p) %.2e ~inv(p_nj) %.2e | invPnj %.2e | "
                      "fp16 %.2e | "
                      "TL %.2e TLR %.2e TLB %.2e | VS %.2e\n",
                      base, cIvp, cIvpNj, cIp, cIpNj, cIpnjNj, cFp16, cTL, cTLR, cTLB, cVs);
        *report += line;
    }
    return true;
}

bool narrow_g_scene(uint8_t* block, uint32_t size, const SceneNarrow& n, std::string* report) {
    if (size < 2 * kViewSize) return false;
    return narrow_scene_view(block, 0, n, report) && narrow_scene_view(block, kViewSize, n, report);
}

}  // namespace f1f
