# Native-backed libraries look classes up by name from C++: keep them whole.
-keep class com.google.mediapipe.** { *; }
-keep class com.google.protobuf.** { *; }
-keep class org.opencv.** { *; }
-keep class org.jcodec.** { *; }
-dontwarn **
