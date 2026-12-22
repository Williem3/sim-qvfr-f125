cmake_minimum_required(VERSION 3.21)
project(sqvfr_f125_mod C CXX)

# Sim-QVFR's mod headers with the separate-eyes entry (SqvfrFocusImages::separate_eyes): a checkout of the branch that
# has it until a released SDK does.
set(SQVFR_REPO "" CACHE PATH "Sim-QVFR checkout")
if(NOT EXISTS "${SQVFR_REPO}/sdk/cmake/SqvfrMod.cmake")
  message(FATAL_ERROR "Set SQVFR_REPO to a Sim-QVFR checkout with SqvfrFocusImages::separate_eyes (-DSQVFR_REPO=...)")
endif()
set(SQVFR_SDK_INCLUDE "${SQVFR_REPO}/src/mod_api")
include(${SQVFR_REPO}/sdk/cmake/SqvfrMod.cmake)

# The focus views: the game's command lists recorded through D3D12 API hooks and replayed into copies of its textures,
# with the camera narrowed to the focus box.
set(F1FOCUS "${CMAKE_CURRENT_LIST_DIR}/focus" CACHE PATH "focus library sources")
set(F1FOCUS_SOURCES
  ${F1FOCUS}/recorder.cpp ${F1FOCUS}/vt_index.c ${F1FOCUS}/buffers.cpp ${F1FOCUS}/camera.cpp ${F1FOCUS}/shaders.cpp
  ${F1FOCUS}/descriptors.cpp ${F1FOCUS}/scene.cpp ${F1FOCUS}/chain.cpp)

sqvfr_add_mod(f125
  SOURCES f125.cpp ${F1FOCUS_SOURCES}
  MANIFEST ${CMAKE_CURRENT_LIST_DIR}/mod.json
  SETTINGS ${CMAKE_CURRENT_LIST_DIR}/settings.json)
target_include_directories(sqvfr_mod_f125 PRIVATE ${F1FOCUS})
target_link_libraries(sqvfr_mod_f125 PRIVATE d3d12)

# Development only (off by default): the same mod for a small D3D12/OpenVR test program without anti-cheat, for trying
# it in the headset, and a check that the hooks go on a system D3D12 device.
option(F125_DEV "Build the test-program variant and the hook check" OFF)
if(F125_DEV)
  sqvfr_add_mod(f1test
    SOURCES f125.cpp ${F1FOCUS_SOURCES}
    MANIFEST ${CMAKE_CURRENT_LIST_DIR}/testgame/mod.json)
  target_include_directories(sqvfr_mod_f1test PRIVATE ${F1FOCUS})
  target_compile_definitions(sqvfr_mod_f1test PRIVATE F125_TESTGAME)
  target_link_libraries(sqvfr_mod_f1test PRIVATE d3d12)

  add_executable(f1focus_hooktest ${CMAKE_CURRENT_LIST_DIR}/testgame/hooktest.cpp ${F1FOCUS_SOURCES})
  target_include_directories(f1focus_hooktest PRIVATE ${F1FOCUS})
  target_link_libraries(f1focus_hooktest PRIVATE d3d12)

  add_executable(f1focus_stresstest ${CMAKE_CURRENT_LIST_DIR}/testgame/stresstest.cpp ${F1FOCUS_SOURCES})
  target_include_directories(f1focus_stresstest PRIVATE ${F1FOCUS})
  target_link_libraries(f1focus_stresstest PRIVATE d3d12 dxgi d3dcompiler dbghelp)
  target_compile_options(f1focus_stresstest PRIVATE /Zi)
  target_link_options(f1focus_stresstest PRIVATE /DEBUG)
endif()
