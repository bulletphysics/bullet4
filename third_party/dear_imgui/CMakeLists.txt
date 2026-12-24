# Trimmed Dear ImGui 1.92.7 + OpenGL3 renderer backend (dynamic font atlas support)
add_library(dear_imgui STATIC
  imgui.cpp
  imgui_draw.cpp
  imgui_tables.cpp
  imgui_widgets.cpp
  backends/imgui_impl_opengl3.cpp
)
set_target_properties(dear_imgui PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(dear_imgui PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${CMAKE_CURRENT_SOURCE_DIR}/backends"
)
target_compile_features(dear_imgui PUBLIC cxx_std_11)
