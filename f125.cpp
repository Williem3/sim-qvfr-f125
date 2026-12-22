// F1 25 mod for Sim-QVFR: the focus views drawn by replaying the game's own command lists into copies of its
// textures, with the camera narrowed to the focus box (f1focus). API-level D3D12 hooks only: the game's code, files
// and memory are never touched, and nothing here bypasses or hides from the game's anti-cheat.
#include <windows.h>
#include <d3d12.h>
#include <wrl/client.h>

#include <cmath>
#include <cstdio>
#include <string>

#include "focus_mod.h"
#include "mod.hpp"

namespace {

using Microsoft::WRL::ComPtr;

class Focus final : public sqvfr::FocusImages {
  public:
    explicit Focus(const SqvfrHost* host) : host_(host) {}

    void set_eye_size(uint32_t w, uint32_t h) { eyeW_ = w, eyeH_ = h; }

    // F1 25 submits each eye in a swapchain of its own (OpenVR through OpenComposite).
    bool separate_eyes() override { return true; }

    // Before the game makes its device: the hooks go on the D3D12 interfaces through a temporary device of the same
    // kind, so the game's heaps and lists are seen from their start.
    void early(const SqvfrFocusImagesStart&) override {
        ComPtr<ID3D12Device> d;
        if (FAILED(D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&d)))) {
            log("f125 mod: no temporary D3D12 device; no focus views");
            return;
        }
        const char* failed = nullptr;
        hooked_ = f1f::focus_install_hooks(d.Get(), &failed);
        // Kept: D3D12 has one device per adapter, so the game gets this same device and the hooks keep a live one.
        if (hooked_) early_ = d.Detach();
        char line[160];
        std::snprintf(line, sizeof(line),
                      hooked_ ? "f125 mod: D3D12 hooks in place"
                              : "f125 mod: D3D12 hooks (%s) could not be placed; no focus views",
                      failed);
        log(line);
    }

    bool start(const SqvfrFocusImagesStart& s) override {
        auto* device = static_cast<ID3D12Device*>(s.device);
        box_ = s.boxFraction > 0 ? s.boxFraction : 0.3;
        const double pixelScale = s.pixelScale > 0 ? s.pixelScale : 1.0;
        if (!hooked_ && device)
            hooked_ = f1f::focus_install_hooks(device);  // no `early`: late, may miss the first heaps
        if (early_ && device != early_)
            log("f125 mod: the game's device is not the early one (hooks may act on a stale device)");
        char line[256];
        std::snprintf(line, sizeof(line),
                      "f125 mod: start (compose %d, box %.2f, pixel scale %.2f, eyes %ux%u, hooks %s)", s.compose, box_,
                      pixelScale, eyeW_, eyeH_, hooked_ ? "yes" : "no");
        log(line);
        if (!s.compose || !device || !hooked_ || !eyeW_ || !eyeH_) return false;
        // [experiment] qvfr_off_test=1 (development cores): refuse as on a build this mod doesn't know
        if (sqvfr::qvfr_off_test(host_, SQVFR_QVFR_OFF_TEST_START)) {
            sqvfr::qvfr_off(host_, SQVFR_QVFR_OFF_GAME_BUILD, "qvfr_off_test (a test)");
            return false;
        }
        // The mod's settings (settings.json, the launcher's Game tab), both off by default: the guard band (the focus
        // views drawn wider than the box, their middle shown; at the start only) and the mip bias (live).
        const double guardPercent = sqvfr::setting_float(host_, "guard_percent", 0.0);
        const float guard = guardPercent > 0 && guardPercent <= 30 ? float(1.0 + guardPercent / 100.0) : 1.0f;
        mipBias_ = read_mip_bias();
        f1f::focus_set_guard(guard);
        f1f::focus_set_mip_bias(mipBias_);
        std::snprintf(line, sizeof(line), "f125 mod: settings: guard band %.0f%%, mip bias %.2f%s", (guard - 1) * 100.0,
                      mipBias_, guard > 1 || mipBias_ != 0 ? "" : " (both off)");
        log(line);
        const f1f::FocusTest test = read_test();
        f1f::focus_set_test(test);
        std::snprintf(
            line, sizeof(line),
            "f125 mod: test switches: stage %d, fill %d, right eye %d, draws off %d, indirect off %d, compute "
            "off %d, copies off %d, lists %u, wait %d",
            test.stage, test.fill, test.right, test.skipDraws, test.skipIndirect, test.skipCompute, test.skipCopies,
            test.maxLists, test.wait);
        log(line);
        // The focus view covers the box (zoom 1/box); its image is box x pixel scale of the eye each way (and the guard
        // band's more round it).
        const float zoom = float(1.0 / box_);
        const float scale = float(box_ * pixelScale) * guard;
        wchar_t tmp[MAX_PATH] = {};
        GetTempPathW(MAX_PATH, tmp);
        char logPath[MAX_PATH * 3] = {};
        WideCharToMultiByte(CP_UTF8, 0, (std::wstring(tmp) + L"sim-qvfr-f125-focus.txt").c_str(), -1, logPath,
                            sizeof(logPath), nullptr, nullptr);
        f1f::focus_begin(device, eyeW_, eyeH_, zoom, scale, logPath);
        // the box's height (0: as its width): the camera narrowed more or less upright than across
        const double boxY = s.boxFractionY > 0 ? s.boxFractionY : box_;
        f1f::focus_set_zoom(zoom, float(1.0 / boxY));
        return true;
    }

    void frame_end() override {
        f1f::focus_frame();
        // The mip bias, live from the headset menu: read about once a second, never per draw.
        if (++settingFrames_ >= 72) {
            settingFrames_ = 0;
            const float b = read_mip_bias();
            if (b != mipBias_) {
                mipBias_ = b;
                f1f::focus_set_mip_bias(b);
                char line[96];
                std::snprintf(line, sizeof(line), "f125 mod: mip bias now %.2f", b);
                log(line);
            }
        }
        // [experiment] qvfr_off_test=N (development cores): the safety stop N seconds in, to check it and its notice
        if (!saidOff_ && sqvfr::qvfr_off_test(host_, SQVFR_QVFR_OFF_TEST_RUNNING))
            f1f::focus_stop("qvfr_off_test (a test)");
        // The safety stop: the headset says "Sim-QVFR is off" once; the core shows the game's eyes as they are.
        if (!saidOff_ && f1f::focus_stopped()) {
            saidOff_ = offNotice_ = true;
            char line[200];
            std::snprintf(line, sizeof(line), "f125 mod: focus views off for this launch: %s", f1f::focus_stopped());
            log(line);
        }
        if (!saidLive_ && f1f::focus_live()) {
            saidLive_ = true;
            log("f125 mod: the game's eye image found; focus views running");
        }
        // The game draws in a way this mod doesn't follow (an update): its eye images never found.
        if (!saidLive_ && !saidOff_ && ++searchFrames_ == 1800) {
            f1f::focus_stop("the game's eye images were not found in 1800 frames");  // said above next frame
        }
    }

    // The headset's "Sim-QVFR is off" notice, once, after the focus views stopped while running.
    bool take_off_notice() override {
        const bool n = offNotice_;
        offNotice_ = false;
        return n;
    }

    // Live, from the headset menu: the focus box's size (each frame says the box it was drawn with), and Stock.
    void set_box(double box, double boxY) override {
        if (box > 0.01 && box <= 1.0)
            f1f::focus_set_zoom(float(1.0 / box), float(1.0 / (boxY > 0.01 && boxY <= 1.0 ? boxY : box)));
    }
    void set_stock(bool on) override { f1f::focus_pause(on); }

    // Eye tracking: the box follows the gaze (each eye's box centre off its forward axis, in its NDC).
    void set_gaze(const float (&ndc)[2][2]) override { f1f::focus_set_gaze(ndc); }

    bool focus_image(SqvfrFocusImage& out) override {
        ID3D12Resource* image = f1f::focus_output();
        if (!image) return false;
        out.image = image;
        out.state = D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE;
        f1f::focus_box_used(out.box, out.boxY);  // the box this image was drawn with
        f1f::focus_gaze_used(out.offset);        // where each eye's box was drawn (the gaze of that frame)
        return true;
    }

  private:
    void log(const char* line) { host_->log(SQVFR_LOG_INFO, line); }
    // settings.json's test switches (their defaults are the normal run), at the start only
    f1f::FocusTest read_test() const {
        const auto number = [&](const char* key, long long def, long long least, long long most) {
            const long long v = sqvfr::setting_int(host_, key, def);
            return v >= least && v <= most ? v : def;
        };
        f1f::FocusTest t;
        t.stage = int(number("test_stage", t.stage, 1, 4));
        t.fill = int(number("test_fill", t.fill, 0, 2));
        t.right = sqvfr::setting_on(host_, "test_right_eye", t.right);
        t.skipDraws = sqvfr::setting_on(host_, "test_no_draws", false);
        t.skipIndirect = sqvfr::setting_on(host_, "test_no_indirect", false);
        t.skipCompute = sqvfr::setting_on(host_, "test_no_compute", false);
        t.skipCopies = sqvfr::setting_on(host_, "test_no_copies", false);
        t.maxLists = uint32_t(number("test_lists", 0, 0, 200));
        t.wait = sqvfr::setting_on(host_, "test_wait", false);
        return t;
    }
    // settings.json's mip_bias: 0 (off) to -2 (sharper textures in the focus views)
    float read_mip_bias() const {
        const double b = sqvfr::setting_float(host_, "mip_bias", 0.0);
        return b >= -2.0 && b <= 0.0 ? float(b) : 0.0f;
    }

    const SqvfrHost* host_;
    float mipBias_ = 0;
    uint32_t settingFrames_ = 0;
    uint32_t eyeW_ = 0, eyeH_ = 0;
    double box_ = 0.3;
    bool hooked_ = false, saidLive_ = false, saidOff_ = false, offNotice_ = false;
    uint32_t searchFrames_ = 0;
    ID3D12Device* early_ = nullptr;
};

class F125 final : public sqvfr::Mod {
  public:
    explicit F125(const SqvfrHost* host) : host_(host), focus_(host), table_(sqvfr::focus_images_table(focus_)) {}

    int32_t has_qvfr() override { return 1; }
    void views_offered(uint32_t w, uint32_t h) override {
        focus_.set_eye_size(w, h);
        char line[96];
        std::snprintf(line, sizeof(line), "f125 mod: eyes offered %ux%u", w, h);
        host_->log(SQVFR_LOG_INFO, line);
    }
    const SqvfrFocusImages* focus_images() override { return &table_; }
    // Convergence: where the player looks (the left eye's gaze, no convergence) and how far away that is, from the
    // game's scene depth; the core turns both eyes' boxes to meet there.
    void qvfr_set_fixation_aim(const float (&tan)[2], bool valid) override { f1f::focus_set_fixation_aim(tan, valid); }
    double qvfr_fixation_m() override { return f1f::focus_fixation_m(); }
    // Every stereo xrLocateViews: the eyes' FOV, by which the game's cameras are recognised.
    void qvfr_note_views(const SqvfrView* views, uint32_t count) override {
        if (!views || count < 2) return;
        float tan[2][4];
        for (int e = 0; e < 2; ++e)
            for (int k = 0; k < 4; ++k) tan[e][k] = std::tan(views[e].fov[k]);
        if (!saidFov_) {
            saidFov_ = true;
            char line[200];
            std::snprintf(line, sizeof(line),
                          "f125 mod: the headset's FOV (tangents) left %.4f/%.4f/%.4f/%.4f, right %.4f/%.4f/%.4f/%.4f",
                          tan[0][0], tan[0][1], tan[0][2], tan[0][3], tan[1][0], tan[1][1], tan[1][2], tan[1][3]);
            host_->log(SQVFR_LOG_INFO, line);
        }
        f1f::focus_set_fov(tan);
    }

  private:
    const SqvfrHost* host_;
    Focus focus_;
    SqvfrFocusImages table_;
    bool saidFov_ = false;
};

}  // namespace

extern "C" __declspec(dllexport) const SqvfrMod* sqvfr_mod_entry(const SqvfrHost* host) {
    if (!host || host->abi != SQVFR_ABI_VERSION || !host->gameId) return nullptr;
    const std::string game = host->gameId;
#ifdef F125_TESTGAME
    if (game != "f1test") return nullptr;  // development build for the test program (no anti-cheat)
#else
    if (game != "f125") return nullptr;
#endif
    static F125 mod(host);
    static const SqvfrMod table = sqvfr::mod_table(mod, game == "f1test" ? "f1test" : "f125");
    return &table;
}
