pluginManagement { repositories { google(); mavenCentral(); gradlePluginPortal() } }
dependencyResolutionManagement { repositories { google(); mavenCentral() } }
rootProject.name = "FaceStudio"
include(":app")
include(":sdcpp") // LTX-Video engine (stable-diffusion.cpp + ggml Vulkan), from LLM Hub (PolyForm Noncommercial)
