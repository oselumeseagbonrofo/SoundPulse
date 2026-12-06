import "dart:async";
import "dart:io";

import "package:flutter/services.dart";
import "package:path_provider/path_provider.dart";

import "../models/inference_event.dart";

class RuntimeBridge {
  RuntimeBridge()
      : _events = const EventChannel("soundpulse.runtime/events"),
        _methods = const MethodChannel("soundpulse.runtime/methods");

  final EventChannel _events;
  final MethodChannel _methods;

  Stream<InferenceEvent> streamEvents() {
    return _events.receiveBroadcastStream().map((dynamic raw) {
      final map = raw as Map<dynamic, dynamic>;
      return InferenceEvent.fromMap(map);
    });
  }

  Future<String> _copyAssetToLocalFile(
      String assetPath, String localFileName) async {
    try {
      final String? nativePath = await _methods.invokeMethod<String>(
        "copyAssetToFile",
        <String, dynamic>{
          "assetPath": assetPath,
          "fileName": localFileName,
        },
      );
      if (nativePath != null && nativePath.isNotEmpty) {
        return nativePath;
      }
    } on MissingPluginException {
      // Fall back to Flutter rootBundle copy in headless/test environments.
    }

    final directory = await getApplicationDocumentsDirectory();
    final localFile = File("${directory.path}/$localFileName");
    final data = await rootBundle.load(assetPath);
    final bytes =
        data.buffer.asUint8List(data.offsetInBytes, data.lengthInBytes);
    await localFile.writeAsBytes(bytes, flush: true);
    return localFile.path;
  }

  Future<Map<String, dynamic>> _runtimeAssetArgs(String backbone) async {
    final String classLabelsPath = await _copyAssetToLocalFile(
      "assets/config/class_labels.json",
      "class_labels.json",
    );
    final String preprocessingConfigPath = await _copyAssetToLocalFile(
      "assets/config/preprocessing_config.json",
      "preprocessing_config.json",
    );
    final String normalizedBackbone = backbone.trim().toLowerCase();
    final String thresholdDefaultsPath = await _copyAssetToLocalFile(
      "assets/models/$normalizedBackbone/threshold_defaults.json",
      "threshold_defaults_$normalizedBackbone.json",
    );

    if (normalizedBackbone == "embeddinggemma2") {
      final String modelPath = await _copyAssetToLocalFile(
        "assets/models/embeddinggemma2/audio_encoder.tflite",
        "embeddinggemma2_audio_encoder.tflite",
      );
      final String adapterModelPath = await _copyAssetToLocalFile(
        "assets/models/embeddinggemma2/audio_adapter.tflite",
        "embeddinggemma2_audio_adapter.tflite",
      );
      final String prototypeStorePath = await _copyAssetToLocalFile(
        "assets/models/embeddinggemma2/prototype_store.json",
        "prototype_store_embeddinggemma2.json",
      );
      return <String, dynamic>{
        "backbone": "embeddinggemma2",
        "modelPath": modelPath,
        "adapterModelPath": adapterModelPath,
        "classLabelsPath": classLabelsPath,
        "preprocessingConfigPath": preprocessingConfigPath,
        "thresholdDefaultsPath": thresholdDefaultsPath,
        "prototypeStorePath": prototypeStorePath,
      };
    }

    // 2. Copy backbone-specific files to local files
    final String modelAsset;
    final String protoAsset;
    if (normalizedBackbone == "ced_tiny" || normalizedBackbone == "ced-tiny") {
      modelAsset = "assets/models/ced_tiny/ced_tiny_embedding.tflite";
      protoAsset = "assets/models/ced_tiny/prototype_store.json";
    } else if (normalizedBackbone == "tiny_cnn") {
      modelAsset = "assets/models/tiny_cnn/tinycnn_embedding.tflite";
      protoAsset = "assets/models/tiny_cnn/prototype_store.json";
    } else {
      modelAsset = "assets/models/yamnet/yamnet_embedding.tflite";
      protoAsset = "assets/models/yamnet/prototype_store.json";
    }

    final String modelPath = await _copyAssetToLocalFile(
      modelAsset,
      "${normalizedBackbone}_embedding.tflite",
    );
    final String prototypeStorePath = await _copyAssetToLocalFile(
      protoAsset,
      "prototype_store_$normalizedBackbone.json",
    );

    return <String, dynamic>{
      "backbone": normalizedBackbone,
      "modelPath": modelPath,
      "classLabelsPath": classLabelsPath,
      "preprocessingConfigPath": preprocessingConfigPath,
      "thresholdDefaultsPath": thresholdDefaultsPath,
      "prototypeStorePath": prototypeStorePath,
    };
  }

  Future<void> initializeRuntime({required String backbone}) async {
    return _methods.invokeMethod<void>(
      "initializeRuntime",
      await _runtimeAssetArgs(backbone),
    );
  }

  Future<void> startMonitoring(
      {required String mode, required String backbone}) async {
    final Map<String, dynamic> args = await _runtimeAssetArgs(backbone);
    args["mode"] = mode;
    return _methods.invokeMethod<void>("startMonitoring", args);
  }

  Future<void> stopMonitoring() {
    return _methods.invokeMethod<void>("stopMonitoring");
  }

  Future<bool> isMonitoringActive() async {
    return await _methods.invokeMethod<bool>("isMonitoringActive") ?? false;
  }

  Future<void> updateMode(String mode) {
    return _methods
        .invokeMethod<void>("updateMode", <String, dynamic>{"mode": mode});
  }

  Future<void> setContextAware(bool enabled) {
    return _methods.invokeMethod<void>(
        "setContextAware", <String, dynamic>{"enabled": enabled});
  }

  Future<List<InferenceEvent>> pushAudioPcm(List<double> samples) async {
    final response = await _methods.invokeMethod<List<dynamic>>(
      "pushAudioPcm",
      <String, dynamic>{"samples": samples},
    );
    if (response == null) {
      return const <InferenceEvent>[];
    }
    return response.map((dynamic raw) {
      final map = raw as Map<dynamic, dynamic>;
      return InferenceEvent.fromMap(map);
    }).toList(growable: false);
  }

  Future<List<double>> extractEmbeddingFromPcm(List<double> samples) async {
    final response = await _methods.invokeMethod<List<dynamic>>(
      "extractEmbeddingFromPcm",
      <String, dynamic>{"samples": samples},
    );
    return (response ?? const <dynamic>[])
        .map((dynamic value) => (value as num).toDouble())
        .toList(growable: false);
  }

  Future<void> updatePrototype({
    required String label,
    required List<double> embedding,
  }) {
    return _methods.invokeMethod<void>("updatePrototype", <String, dynamic>{
      "label": label,
      "embedding": embedding,
    });
  }

  Future<void> resetPrototype(String label) {
    return _methods.invokeMethod<void>(
      "resetPrototype",
      <String, dynamic>{"label": label},
    );
  }

  Future<void> showNotification({required String title, required String body}) {
    return _methods.invokeMethod<void>("showNotification", <String, dynamic>{
      "title": title,
      "body": body,
    });
  }

  Future<void> vibrate(String pattern) {
    return _methods.invokeMethod<void>("vibrate", <String, dynamic>{"pattern": pattern});
  }

  Future<void> triggerCameraFlash(String pattern) {
    return _methods.invokeMethod<void>("triggerCameraFlash", <String, dynamic>{"pattern": pattern});
  }

  Future<bool> hasCameraPermission() async {
    return await _methods.invokeMethod<bool>("hasCameraPermission") ?? false;
  }

  Future<void> requestCameraPermission() {
    return _methods.invokeMethod<void>("requestCameraPermission");
  }

  Future<void> requestNotificationPermission() {
    return _methods.invokeMethod<void>("requestNotificationPermission");
  }

  Future<bool> isBatteryOptimizationIgnored() async {
    return await _methods.invokeMethod<bool>("isBatteryOptimizationIgnored") ?? true;
  }

  Future<void> requestIgnoreBatteryOptimizations() {
    return _methods.invokeMethod<void>("requestIgnoreBatteryOptimizations");
  }

  Future<String?> getActiveCriticalAlert() {
    return _methods.invokeMethod<String?>("getActiveCriticalAlert");
  }

  Future<void> clearActiveCriticalAlert() {
    return _methods.invokeMethod<void>("clearActiveCriticalAlert");
  }

  void setCriticalAlertListener(void Function(String sound) listener) {
    _methods.setMethodCallHandler((MethodCall call) async {
      if (call.method == "onCriticalAlertReceived") {
        final Map<dynamic, dynamic>? args = call.arguments as Map<dynamic, dynamic>?;
        final String? sound = args?["sound"] as String?;
        if (sound != null) {
          listener(sound);
        }
      }
    });
  }

  Future<int> getBatteryLevel() async {
    return await _methods.invokeMethod<int>("getBatteryLevel") ?? -1;
  }

}

