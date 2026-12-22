# F1 25 focus views (Sim-QVFR mod)

Quad views for F1 25 (D3D12, OpenVR through OpenComposite). The periphery is the game's own two eyes at Sim-QVFR's
periphery size; the focus views are drawn by this mod and handed to the core through `SqvfrFocusImages`.

Needs the core's `separate_eyes` entry (F1 25 submits each eye in a swapchain of its own): set `minSimQvfr` in
`mod.json` to the first release that has it.

## How it works

1. **Hooks (API level only).** In `early`, before the game makes its device, a temporary D3D12 device is made and the
   methods of the D3D12 interfaces are hooked in their vtables: command list recording, queue submission, resource,
   heap and descriptor creation. D3D12 has one device per adapter, so the game gets that same device; it is kept alive.
   Methods of newer device versions (Device4/8/10) are hooked only where the runtime has them. The game's code, files
   and memory are never touched, and nothing here bypasses or hides from the anti-cheat.
2. **Recording.** Every command list the game records is kept as a list of calls (`recorder.cpp`), with the descriptors
   and buffers it binds (`descriptors.cpp`, `buffers.cpp`).
3. **Finding the eyes.** OpenComposite copies each eye out in a list with no draws and one copy of an eye-sized texture.
   The first two such textures are the eyes; the left eye is the one whose last write comes first in the frame.
4. **Replaying the chain.** Each frame, after the game submits the lists that write an eye, the mod replays those lists
   on the game's queue into shadow copies of the textures they write (`chain.cpp`). Shadow textures are made at the
   focus image's size; sizes, viewports, scissors and dispatch groups in the replay are scaled to it.
5. **Narrowing the camera.** In the replay, the camera's projection in the constant buffers (the scene block, else
   per-object root constants) is narrowed to the focus box around the gaze: `x' = zoom (x - cx w)`
   (`camera.cpp`). The lens mask draws are skipped, since a narrowed view would black out the image's corners.
6. **Convergence.** After the left eye's replay, 3x3 texels of its scene depth (the eye-sized depth target bound with
   the left eye's image, else the one bound most often) round `qvfr_set_fixation_aim`'s direction are copied to a
   readback buffer; a frame later their median, as metres along that ray (reversed Z, near plane 0.03), is
   `qvfr_fixation_m`. Nothing waits for the GPU.
7. **Hand-off.** Both eyes' shadow images are copied into one double-wide sRGB image, which `focus_image` returns with
   the gaze each eye was drawn at.

When the eyes finish in separate lists (F1 25), the right eye replays only the lists after the left eye's writer.

## Limits

- **GPU and CPU cost.** The focus views replay the whole frame's work up to each eye, so each eye's cost is close to
  the game's own frame at the focus image's size. The win is from the smaller periphery, and from a focus image smaller
  than the eye.
- **Projection matcher.** The camera is recognised by its projection. Each eye's y scale and off-axis offset are learnt
  in the first frames from the game's own camera-shaped matrices: reversed Z with F1 25's near plane (0.03); the most
  seen projection with the axis left of centre is the left eye's. They come from the headset's FOV instead where the
  core hands it over (`qvfr_note_views`; today it does not on this path). A headset whose two eyes have the same
  projection can't be told apart by it. If no camera matches, the log says so and the focus views show the whole eye.
- **Safety stop.** The focus views turn off for the session (the core then shows the game's eyes as they are) when the
  device is removed, the replay's list is refused 10 times in a row, or they take more than 20 ms CPU or 50 ms GPU per
  frame for two ~3 s stretches in a row. The log has each stretch's cost for the first ten.
- **Live settings.** The focus box's size (`set_box`) and Stock (`set_stock`) apply from the next frame; the focus
  views' pixel density (`set_size`) and the periphery's size apply at the next launch. A frame whose camera was not
  found (a menu, a loading screen) hands on no focus image. A stop shows the core's notice (`take_off_notice`); the eye
  images not found in 1800 frames stops them too. `[experiment] qvfr_off_test` works as the SDK describes.
- **Waits for the track.** Nothing is replayed until the game's camera is found (a loading screen or a menu has none);
  the game's eyes go out as they are until then. A fault in the replay stops the focus views for that launch instead
  of the game, naming the list, the op and the module in the log; a replay still running after 1 s writes where it is.
- **Freed buffers.** Each buffer the game makes carries a small note of ours (D3D12 private data) that drops it from
  the address lookup when the game destroys it, so the camera search never reads a buffer that is gone (loading screens
  free many); the reads themselves are guarded too.
  Each texture or buffer the focus views keep a copy of carries such a note too: when the game destroys it, the copy
  goes before the next frame, so a new resource the game makes at the same address gets a copy of its own size.
- **Crash trail.** A small file next to the focus log (`.trail`, mapped into memory, so it survives a crash) names
  the step the focus views are in and the replay's list and op; the next launch writes where the last one ended into
  the focus log. A removed D3D12 device is logged with its reason at once, also while the focus views wait.
- **The monitor's picture.** The first contents of the copies are read on the game's own queue, after the lists it just
  submitted, and a swapchain's back buffer is never touched: up to 0.2.4 a queue of the mod's own put a barrier on it,
  which removes the device (`DXGI_ERROR_ACCESS_DENIED`, F1 25's crash in the loading screen). `f1focus_stresstest`
  shows it (`window=2 fill=2`).
- **Test switches** (`settings.json`, "finding a crash", at the next start; the defaults are the normal run): how far
  the focus views go (`test_stage`), how the copies are filled (`test_fill`), the right eye's pass, kinds of work left
  out of the replay (draws, indirect draws, compute, copies), only the first lists, and waiting for each replay. The
  focus log says which are set.
- **Mod settings** (`settings.json`, the launcher's Game tab), both off by default: **mip bias** (`mip_bias`, 0 to -2,
  live): the focus views run on mirrors of the game's shader-visible sampler heaps with the bias added (samplers in
  root signatures keep theirs; the log says how many were biased). **Guard band** (`guard_percent`, 0 to 20 %, at the
  next launch): the focus views are drawn that much wider and higher at the same pixel density and their middle is
  handed on, so screen-space effects that break at an image's edge stay outside the box.
- **Constant blocks** are read straight from CPU-visible memory (streaming loads), so the CPU never waits on the GPU.
- **Tested** in the headset with a small D3D12/OpenVR test program (both eyes, gaze, focus sizes from 0.14x to 1.16x of
  the eye) and against a PIX capture of an F1 25 frame offline. In F1 25 itself, with the signed
  2.0.4-f125test2 core and the signed 0.2.3 under the anti-cheat: the mod loads and finds both eyes, then the game
  crashed in the loading screen (see The monitor's picture). 0.2.5's fix waits for a signed build.
  The right eye's own pass could not be checked in the capture (its right eye renders black there).

## Build

```
cmake -S . -B build -DSQVFR_REPO=<Sim-QVFR checkout>
cmake --build build --config Release
```

`SQVFR_REPO` is a Sim-QVFR checkout with `SqvfrFocusImages::separate_eyes` (Williem3/Sim-QVFR pull request 115,
commit a0765ef0, the 2.0.4-f125test1 core).

`-DF125_DEV=ON` adds the test-program variant (`f1test`, under `testgame/`) and `f1focus_hooktest`, a check that the
hooks go on a system D3D12 device and that a second device is the same.

The mod writes its own log to `%TEMP%\sim-qvfr-f125-focus.txt`.
