# Native-backed libraries look classes up by name from C++: keep them whole.
-keep class com.google.mediapipe.** { *; }
-keep class com.google.protobuf.** { *; }
-keep class org.opencv.** { *; }
-dontwarn **
# MediaPipe's logger (Flogger) finds its backend by class name; without these, face detection crashes.
-keep class com.google.common.flogger.** { *; }
-keep class com.google.common.** { *; }
-keep class ai.onnxruntime.** { *; }
-keep class com.google.ai.edge.litert.** { *; }
# Video engine: native code calls these by name.
-keep class com.llmhub.llmhub.videogen.** { *; }
-keep class com.google.ai.edge.litertlm.** { *; }
