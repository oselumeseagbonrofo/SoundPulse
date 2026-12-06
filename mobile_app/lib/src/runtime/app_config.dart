class AppConfig {
  /// The default active ML backbone model.
  /// Supported values:
  /// - "ced_tiny" (CED-Tiny ProtoNet LiteRT pipeline, 192-d)
  /// - "yamnet" (YAMNet backbone pipeline, 1024-d)
  /// - "tiny_cnn" (Tiny CNN / MobileNetV4 pipeline, 1024-d)
  /// - "embeddinggemma2" (EmbeddingGemma 2 audio encoder only via LiteRT, 512-d)
  static const String activeBackbone = "ced_tiny";

  static const List<String> supportedBackbones = <String>[
    "ced_tiny",
    "yamnet",
    "tiny_cnn",
    "embeddinggemma2",
  ];
}
