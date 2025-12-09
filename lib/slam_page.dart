import 'dart:async';
import 'dart:math';
import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:google_mlkit_object_detection/google_mlkit_object_detection.dart';
import 'package:image/image.dart' as img;
import 'package:sensors_plus/sensors_plus.dart';

class SLAMPage extends StatefulWidget {
  const SLAMPage({super.key});

  @override
  State<SLAMPage> createState() => _SLAMPageState();
}

class _SLAMPageState extends State<SLAMPage> {
  CameraController? _cameraController;
  List<CameraDescription>? _cameras;
  bool _isInitialized = false;
  bool _isDetecting = false;
  
  // Landmark detection
  ObjectDetector? _objectDetector;
  List<DetectedLandmark> _landmarks = [];
  
  // Feature detection (FAST corners)
  List<FeaturePoint> _features = [];
  List<FeaturePoint> _previousFeatures = []; // For feature tracking
  bool _isExtractingFeatures = false;
  int _frameCounter = 0;
  static const int _featureExtractionInterval = 2; // Process every 2nd frame for better tracking
  
  // IMU sensors for SLAM
  StreamSubscription? _accelSub;
  StreamSubscription? _gyroSub;
  Timer? _slamTimer;
  
  // SLAM navigation state
  double _slamX = 0.0; // Current X position (meters)
  double _slamY = 0.0; // Current Y position (meters)
  double _slamYaw = 0.0; // Current heading (radians)
  double _slamVx = 0.0; // Velocity X
  double _slamVy = 0.0; // Velocity Y
  
  // IMU data
  double _rawAx = 0.0, _rawAy = 0.0, _rawGz = 0.0;
  double _ax = 0.0, _ay = 0.0, _gz = 0.0;
  
  // Movement detection
  bool _isRotatingOnly = false;
  int _rotationOnlyFrames = 0;
  
  // SLAM map with directional anchors
  final List<MapAnchor> _mapAnchors = [];
  final List<Offset> _slamPath = [Offset.zero];
  
  // Visual SLAM state - feature tracking for VIO
  final Map<int, Offset> _featurePositions = {}; // Feature ID -> world position
  final List<Offset> _keyframePositions = [Offset.zero];
  Offset? _lastFeatureCentroid;
  
  // Depth estimation state - temporal smoothing
  final Map<int?, double> _depthHistory = {}; // trackingId -> depth
  final Map<int?, List<double>> _depthBuffer = {}; // trackingId -> depth history for smoothing
  
  // SLAM constants
  static const double _dt = 0.05; // Update interval (50ms)
  static const double _smoothing = 0.1;
  static const double _keyframeInterval = 2.0; // Create keyframe every 2 meters
  
  // Camera calibration parameters - will be calculated from actual camera
  double? _focalLengthPixels;
  double? _sensorWidthMm;
  double? _sensorHeightMm;
  Size? _imageSize;
  
  // Typical smartphone camera parameters (will be refined)
  static const double _typicalSensorWidthMm = 5.76; // mm (1/2.55" sensor)
  static const double _typicalSensorHeightMm = 4.29; // mm
  static const double _typicalFovDegrees = 65.0; // degrees
  
  // Object size assumptions are now adaptive based on relative size in frame
  
  @override
  void initState() {
    super.initState();
    _initializeCamera();
    _initializeObjectDetector();
    _initializeSLAM();
  }
  
  void _initializeSLAM() {
    // Initialize IMU sensors for vertical (portrait) phone orientation
    _accelSub = userAccelerometerEventStream().listen((UserAccelerometerEvent event) {
      // For vertical phone: x = left/right, z = forward/back
      _rawAx = event.x;
      _rawAy = event.z; // Forward/back in portrait
    });
    
    _gyroSub = gyroscopeEventStream().listen((GyroscopeEvent event) {
      // For vertical phone: z-axis is yaw (rotation around vertical axis)
      // In portrait mode, z-axis rotation is correct for yaw
      _rawGz = -event.z; // Negate for correct rotation direction in portrait
    });
    
    // Start SLAM update loop (optimized: 50ms = 20fps)
    _slamTimer = Timer.periodic(Duration(milliseconds: (_dt * 1000).toInt()), _updateSLAM);
  }
  
  void _updateSLAM(Timer timer) {
    // Smooth IMU data with faster response for rotation
    _ax = _ax + _smoothing * (_rawAx - _ax);
    _ay = _ay + _smoothing * (_rawAy - _ay);
    _gz = _gz + (_smoothing * 1.5) * (_rawGz - _gz); // Faster smoothing for rotation
    
    // Detect pure rotation vs movement
    final linearAccel = sqrt(_ax * _ax + _ay * _ay);
    final isRotating = _gz.abs() > 0.08; // Lower threshold for better rotation detection
    final isAccelerating = linearAccel > 0.4; // Significant linear acceleration
    
    // Detect rotation-only mode
    if (isRotating && !isAccelerating) {
      _rotationOnlyFrames++;
      if (_rotationOnlyFrames > 3) { // Faster detection
        _isRotatingOnly = true;
      }
    } else {
      _rotationOnlyFrames = 0;
      _isRotatingOnly = false;
    }
    
    // Update heading (yaw) - always update for vertical phone rotation
    // In portrait mode, z-axis gyro gives yaw rotation
    _slamYaw += _gz * _dt;
    
    // Normalize yaw to -π to π range for stability
    while (_slamYaw > pi) {
      _slamYaw -= 2 * pi;
    }
    while (_slamYaw < -pi) {
      _slamYaw += 2 * pi;
    }
    
    // Only update position if actually moving (not just rotating)
    if (!_isRotatingOnly) {
      // Convert acceleration to world coordinates
      final worldAx = _ax * cos(_slamYaw) - _ay * sin(_slamYaw);
      final worldAy = _ax * sin(_slamYaw) + _ay * cos(_slamYaw);
      
      // Update velocity with better thresholds
      const double accelThreshold = 0.25;
      const double gyroThreshold = 0.05;
      bool isStill = (linearAccel < accelThreshold && _gz.abs() < gyroThreshold);
      
      if (!isStill && isAccelerating) {
        _slamVx += worldAx * _dt;
        _slamVy += worldAy * _dt;
      } else {
        // Stronger decay when still
        _slamVx *= 0.85;
        _slamVy *= 0.85;
      }
      
      // Update position only if velocity is significant
      if (_slamVx.abs() > 0.01 || _slamVy.abs() > 0.01) {
        _slamX += _slamVx * _dt;
        _slamY += _slamVy * _dt;
      }
    } else {
      // Pure rotation - zero out velocity and don't update position
      _slamVx *= 0.8;
      _slamVy *= 0.8;
    }
    
    // Use visual features to correct position (VIO)
    _applyVisualOdometry();
    
    // Add to path only if actually moved
    final currentPos = Offset(_slamX, -_slamY); // Flip Y for display
    if (_slamPath.isEmpty || 
        (_slamPath.last - currentPos).distance > 0.03) { // 3cm threshold
      _slamPath.add(currentPos);
    }
    
    // Create keyframe only if moved enough (not just rotated)
    if (!_isRotatingOnly && (_keyframePositions.isEmpty ||
        (_keyframePositions.last - currentPos).distance > _keyframeInterval)) {
      _keyframePositions.add(currentPos);
      _createMapAnchor(currentPos, _slamYaw);
    }
    
    // Update UI every frame for smooth rotation (but optimize rendering)
    if (mounted) {
      setState(() {});
    }
  }
  
  /// Enhanced Visual-Inertial Odometry: Use feature tracking to correct IMU drift
  void _applyVisualOdometry() {
    if (_features.isEmpty) return;
    
    // Calculate current feature centroid
    final currentCentroid = Offset(
      _features.map((f) => f.position.dx).reduce((a, b) => a + b) / _features.length,
      _features.map((f) => f.position.dy).reduce((a, b) => a + b) / _features.length,
    );
    
    if (_lastFeatureCentroid == null) {
      _lastFeatureCentroid = currentCentroid;
      _previousFeatures = List.from(_features);
      return;
    }
    
    // Calculate feature movement (optical flow)
    final featureMovement = currentCentroid - _lastFeatureCentroid!;
    final movementMagnitude = featureMovement.distance;
    
    // Track features between frames for better rotation/translation estimation
    final (rotationEstimate, translationEstimate) = _estimateMotionFromFeatures();
    
    // Use visual rotation estimate to correct gyro drift
    if (rotationEstimate.abs() > 0.05) {
      // Blend visual rotation with gyro (60% visual, 40% gyro for rotation)
      _slamYaw = _slamYaw * 0.4 + (_slamYaw + rotationEstimate) * 0.6;
      
      // Normalize
      while (_slamYaw > pi) {
        _slamYaw -= 2 * pi;
      }
      while (_slamYaw < -pi) {
        _slamYaw += 2 * pi;
      }
    }
    
    // Detect pure rotation vs translation
    if (movementMagnitude < 8.0 && rotationEstimate.abs() > 0.1) {
      // Pure rotation detected
      _isRotatingOnly = true;
    } else if (translationEstimate.distance > 0.02) {
      // Significant translation detected
      _isRotatingOnly = false;
      
      // Use visual translation estimate (80% visual, 20% IMU)
      _slamX = _slamX * 0.2 + (_slamX + translationEstimate.dx) * 0.8;
      _slamY = _slamY * 0.2 + (_slamY + translationEstimate.dy) * 0.8;
    }
    
    _lastFeatureCentroid = currentCentroid;
    _previousFeatures = List.from(_features);
  }
  
  /// Estimate motion (rotation and translation) from feature tracking
  (double rotation, Offset translation) _estimateMotionFromFeatures() {
    if (_features.isEmpty || _previousFeatures.isEmpty) {
      return (0.0, Offset.zero);
    }
    
    // Match features between frames (simple nearest neighbor)
    final matches = <(FeaturePoint, FeaturePoint)>[];
    for (final currentFeature in _features) {
      FeaturePoint? bestMatch;
      double minDistance = double.infinity;
      
      for (final prevFeature in _previousFeatures) {
        final distance = (currentFeature.position - prevFeature.position).distance;
        if (distance < minDistance && distance < 50.0) { // 50 pixel threshold
          minDistance = distance;
          bestMatch = prevFeature;
        }
      }
      
      if (bestMatch != null) {
        matches.add((currentFeature, bestMatch));
      }
    }
    
    if (matches.length < 5) {
      return (0.0, Offset.zero); // Not enough matches
    }
    
    // Calculate rotation from feature matches
    double totalRotation = 0.0;
    int rotationCount = 0;
    
    // Calculate translation
    Offset totalTranslation = Offset.zero;
    
    for (final (current, previous) in matches) {
      // Calculate vector from image center to feature
      if (_imageSize == null) continue;
      
      final centerX = _imageSize!.width / 2;
      final centerY = _imageSize!.height / 2;
      
      final prevVector = previous.position - Offset(centerX, centerY);
      final currVector = current.position - Offset(centerX, centerY);
      
      // Calculate angle change
      final prevAngle = atan2(prevVector.dy, prevVector.dx);
      final currAngle = atan2(currVector.dy, currVector.dx);
      double angleDiff = currAngle - prevAngle;
      
      // Normalize
      while (angleDiff > pi) {
        angleDiff -= 2 * pi;
      }
      while (angleDiff < -pi) {
        angleDiff += 2 * pi;
      }
      
      totalRotation += angleDiff;
      rotationCount++;
      
      // Translation estimate (simplified)
      final translation = current.position - previous.position;
      totalTranslation += translation;
    }
    
    final avgRotation = rotationCount > 0 ? totalRotation / rotationCount : 0.0;
    final avgTranslation = matches.isNotEmpty 
        ? Offset(totalTranslation.dx / matches.length, totalTranslation.dy / matches.length)
        : Offset.zero;
    
    // Convert pixel translation to meters (rough estimate)
    final translationMeters = Offset(
      avgTranslation.dx * 0.001, // Scale factor
      avgTranslation.dy * 0.001,
    );
    
    // Rotate translation to world coordinates
    final worldTranslation = Offset(
      translationMeters.dx * cos(_slamYaw) - translationMeters.dy * sin(_slamYaw),
      translationMeters.dx * sin(_slamYaw) + translationMeters.dy * cos(_slamYaw),
    );
    
    return (avgRotation, worldTranslation);
  }
  
  void _createMapAnchor(Offset position, double yaw) {
    _mapAnchors.add(MapAnchor(
      position: position,
      heading: yaw,
      timestamp: DateTime.now(),
    ));
    
    // Limit map anchors to prevent memory issues
    if (_mapAnchors.length > 500) {
      _mapAnchors.removeAt(0);
    }
  }
  

  Future<void> _initializeCamera() async {
    try {
      _cameras = await availableCameras();
      if (_cameras == null || _cameras!.isEmpty) {
        if (mounted) {
          ScaffoldMessenger.of(context).showSnackBar(
            const SnackBar(content: Text('No cameras available')),
          );
        }
        return;
      }

      _cameraController = CameraController(
        _cameras![0],
        ResolutionPreset.high,
        enableAudio: false,
      );

      await _cameraController!.initialize();
      
      // Calculate camera intrinsics from actual camera properties
      if (_cameraController != null && _cameraController!.value.isInitialized) {
        final previewSize = _cameraController!.value.previewSize;
        if (previewSize != null) {
          _imageSize = Size(previewSize.height.toDouble(), previewSize.width.toDouble());
          _calculateCameraIntrinsics();
        }
      }
      
      if (mounted) {
        setState(() {
          _isInitialized = true;
        });
        _startImageStream();
      }
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text('Error initializing camera: $e')),
        );
      }
    }
  }

  Future<void> _initializeObjectDetector() async {
    try {
      final options = ObjectDetectorOptions(
        mode: DetectionMode.stream,
        classifyObjects: false,
        multipleObjects: true,
      );
      _objectDetector = ObjectDetector(options: options);
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text('Error initializing object detector: $e')),
        );
      }
    }
  }

  void _startImageStream() {
    if (_cameraController == null || !_cameraController!.value.isInitialized) {
      return;
    }

    _cameraController!.startImageStream((CameraImage image) {
      if (!_isDetecting && _objectDetector != null) {
        _isDetecting = true;
        _detectLandmarks(image);
      }
      
      // Extract corner features from grayscale frame (every Nth frame for performance)
      _frameCounter++;
      if (!_isExtractingFeatures && _frameCounter % _featureExtractionInterval == 0) {
        _isExtractingFeatures = true;
        _extractCornerFeatures(image);
      }
    });
  }

  Future<void> _detectLandmarks(CameraImage image) async {
    if (_objectDetector == null) {
      _isDetecting = false;
      return;
    }

    try {
      final inputImage = _inputImageFromCameraImage(image);
      if (inputImage == null) {
        _isDetecting = false;
        return;
      }

      final List<DetectedObject> objects = await _objectDetector!.processImage(inputImage);
      
      if (mounted) {
        final imageSize = Size(image.width.toDouble(), image.height.toDouble());
        
        // Update image size if changed
        if (_imageSize == null || _imageSize!.width != imageSize.width || _imageSize!.height != imageSize.height) {
          _imageSize = imageSize;
          _calculateCameraIntrinsics();
        }
        
        setState(() {
          _landmarks = objects.map((obj) {
            // Calculate depth for each detected object
            final depth = _calculateDepth(obj.boundingBox, imageSize, obj.trackingId);
            return DetectedLandmark(
              boundingBox: obj.boundingBox,
              trackingId: obj.trackingId,
              depth: depth,
            );
          }).toList();
          
          // Clean up depth buffers for objects that are no longer detected
          final activeTrackingIds = objects.map((o) => o.trackingId).toSet();
          _depthBuffer.removeWhere((id, _) => !activeTrackingIds.contains(id));
          _depthHistory.removeWhere((id, _) => !activeTrackingIds.contains(id));
        });
      }
    } catch (e) {
      debugPrint('Error detecting landmarks: $e');
    } finally {
      _isDetecting = false;
    }
  }

  InputImage? _inputImageFromCameraImage(CameraImage image) {
    try {
      final WriteBuffer allBytes = WriteBuffer();
      for (final Plane plane in image.planes) {
        allBytes.putUint8List(plane.bytes);
      }
      final bytes = allBytes.done().buffer.asUint8List();

      final imageSize = Size(image.width.toDouble(), image.height.toDouble());
      
      // Determine rotation based on camera
      InputImageRotation rotation = InputImageRotation.rotation0deg;
      if (_cameras != null && _cameras!.isNotEmpty) {
        final camera = _cameras![0];
        switch (camera.lensDirection) {
          case CameraLensDirection.front:
            rotation = InputImageRotation.rotation270deg;
            break;
          case CameraLensDirection.back:
            rotation = InputImageRotation.rotation90deg;
            break;
          default:
            rotation = InputImageRotation.rotation0deg;
        }
      }
      
      final inputImageData = InputImageMetadata(
        size: imageSize,
        rotation: rotation,
        format: InputImageFormat.nv21,
        bytesPerRow: image.planes[0].bytesPerRow,
      );

      return InputImage.fromBytes(
        bytes: bytes,
        metadata: inputImageData,
      );
    } catch (e) {
      debugPrint('Error converting camera image: $e');
      return null;
    }
  }

  /// Calculate camera intrinsics from camera properties
  void _calculateCameraIntrinsics() {
    if (_imageSize == null) return;
    
    // Calculate focal length in pixels using FOV
    // FOV = 2 * arctan(sensor_size / (2 * focal_length))
    // focal_length_pixels = (image_width / 2) / tan(FOV / 2)
    final fovRadians = _typicalFovDegrees * pi / 180.0;
    _focalLengthPixels = (_imageSize!.width / 2) / tan(fovRadians / 2);
    
    _sensorWidthMm = _typicalSensorWidthMm;
    _sensorHeightMm = _typicalSensorHeightMm;
    
    debugPrint('Camera intrinsics: focal=${_focalLengthPixels?.toStringAsFixed(2)}px, '
        'sensor=${_sensorWidthMm}mm x ${_sensorHeightMm}mm, '
        'image=${_imageSize!.width}x${_imageSize!.height}');
  }

  /// Calculate depth using multiple methods and combine intelligently
  double _calculateDepth(Rect boundingBox, Size imageSize, int? trackingId) {
    if (_focalLengthPixels == null || _imageSize == null) {
      // Fallback if intrinsics not calculated
      _calculateCameraIntrinsics();
      if (_focalLengthPixels == null) {
        return 2.0; // Default fallback
      }
    }
    
    final focalLengthPixels = _focalLengthPixels!;
    final pixelWidth = boundingBox.width;
    final pixelHeight = boundingBox.height;
    final boxArea = pixelWidth * pixelHeight;
    final imageArea = imageSize.width * imageSize.height;
    final aspectRatio = pixelWidth / pixelHeight;
    
    // Calculate relative size metrics
    final relativeHeight = pixelHeight / imageSize.height;
    final relativeWidth = pixelWidth / imageSize.width;
    final relativeArea = boxArea / imageArea;
    
    // Estimate object type and size based on aspect ratio and relative size
    // Square-ish objects (0.8 < aspect < 1.2) are likely boxes, books, etc.
    // Tall objects (aspect < 0.8) are likely people, bottles, etc.
    // Wide objects (aspect > 1.2) are likely laptops, tablets, etc.
    
    // Method 1: Height-based depth estimation with adaptive object size
    double heightBasedDepth = 0.0;
    if (pixelHeight > 8) { // Minimum pixel height threshold
      double estimatedObjectHeight;
      
      // Adaptive height estimation based on relative size and aspect ratio
      if (relativeHeight > 0.25) {
        // Very large object - likely close (1.5-2.0m)
        estimatedObjectHeight = 1.75;
      } else if (relativeHeight > 0.15) {
        // Large object - medium distance (1.0-1.5m)
        estimatedObjectHeight = 1.25;
      } else if (relativeHeight > 0.08) {
        // Medium object - further away (0.6-1.0m)
        estimatedObjectHeight = 0.8;
      } else if (relativeHeight > 0.04) {
        // Small object - far (0.3-0.6m)
        estimatedObjectHeight = 0.45;
      } else {
        // Very small object - very far (0.2-0.4m)
        estimatedObjectHeight = 0.3;
      }
      
      // Adjust based on aspect ratio
      if (aspectRatio < 0.7) {
        // Tall object - might be taller
        estimatedObjectHeight *= 1.15;
      } else if (aspectRatio > 1.5) {
        // Wide object - might be shorter
        estimatedObjectHeight *= 0.85;
      }
      
      heightBasedDepth = (focalLengthPixels * estimatedObjectHeight) / pixelHeight;
    }
    
    // Method 2: Width-based depth estimation with adaptive sizing
    double widthBasedDepth = 0.0;
    if (pixelWidth > 8) {
      double estimatedObjectWidth;
      
      if (relativeWidth > 0.25) {
        estimatedObjectWidth = 1.0;
      } else if (relativeWidth > 0.15) {
        estimatedObjectWidth = 0.7;
      } else if (relativeWidth > 0.08) {
        estimatedObjectWidth = 0.5;
      } else if (relativeWidth > 0.04) {
        estimatedObjectWidth = 0.35;
      } else {
        estimatedObjectWidth = 0.25;
      }
      
      // Adjust for aspect ratio
      if (aspectRatio > 1.5) {
        // Wide object - might be wider
        estimatedObjectWidth *= 1.2;
      } else if (aspectRatio < 0.7) {
        // Tall object - might be narrower
        estimatedObjectWidth *= 0.8;
      }
      
      widthBasedDepth = (focalLengthPixels * estimatedObjectWidth) / pixelWidth;
    }
    
    // Method 3: Area-based depth estimation with adaptive area
    double areaBasedDepth = 0.0;
    if (relativeArea > 0.0008) { // Minimum area threshold
      // Estimate object area based on relative size
      double estimatedObjectArea;
      
      if (relativeArea > 0.05) {
        estimatedObjectArea = 1.0; // Large object (1m x 1m)
      } else if (relativeArea > 0.02) {
        estimatedObjectArea = 0.5; // Medium-large (0.7m x 0.7m)
      } else if (relativeArea > 0.008) {
        estimatedObjectArea = 0.25; // Medium (0.5m x 0.5m)
      } else if (relativeArea > 0.003) {
        estimatedObjectArea = 0.12; // Small-medium (0.35m x 0.35m)
      } else {
        estimatedObjectArea = 0.06; // Small (0.25m x 0.25m)
      }
      
      areaBasedDepth = sqrt((focalLengthPixels * focalLengthPixels * estimatedObjectArea) / boxArea);
    }
    
    // Method 4: Perspective correction based on position
    final centerX = boundingBox.left + boundingBox.width / 2;
    final centerY = boundingBox.top + boundingBox.height / 2;
    final imageCenterX = imageSize.width / 2;
    final imageCenterY = imageSize.height / 2;
    final distanceFromCenter = sqrt(
      pow(centerX - imageCenterX, 2) + pow(centerY - imageCenterY, 2)
    );
    final maxDistance = sqrt(
      pow(imageSize.width / 2, 2) + pow(imageSize.height / 2, 2)
    );
    final normalizedDistance = distanceFromCenter / maxDistance;
    // Objects at edges appear slightly further due to perspective
    final perspectiveCorrection = 1.0 + (normalizedDistance * 0.15);
    
    // Combine methods with intelligent weighting and validation
    final List<double> validDepths = [];
    final List<double> weights = [];
    
    // Height-based gets highest weight if valid
    if (heightBasedDepth > 0.25 && heightBasedDepth < 20) {
      validDepths.add(heightBasedDepth);
      weights.add(0.55);
    }
    
    // Width-based for cross-validation
    if (widthBasedDepth > 0.25 && widthBasedDepth < 20) {
      // Check if width and height estimates are consistent
      final depthDiff = (heightBasedDepth - widthBasedDepth).abs();
      final avgDepth = (heightBasedDepth + widthBasedDepth) / 2;
      final consistency = depthDiff / (avgDepth + 0.1); // Normalized difference
      
      if (consistency < 0.4) {
        // Consistent estimates - give higher weight
        validDepths.add(widthBasedDepth);
        weights.add(0.30);
      } else {
        // Inconsistent - lower weight
        validDepths.add(widthBasedDepth);
        weights.add(0.15);
      }
    }
    
    // Area-based for additional validation
    if (areaBasedDepth > 0.25 && areaBasedDepth < 20) {
      validDepths.add(areaBasedDepth);
      weights.add(0.15);
    }
    
    double estimatedDepth = 2.0; // Default fallback
    
    if (validDepths.isNotEmpty) {
      // Calculate weighted average
      double weightedSum = 0.0;
      double weightSum = 0.0;
      for (int i = 0; i < validDepths.length; i++) {
        weightedSum += validDepths[i] * weights[i];
        weightSum += weights[i];
      }
      estimatedDepth = weightedSum / weightSum;
      
      // Apply perspective correction
      estimatedDepth *= perspectiveCorrection;
      
      // Outlier detection - if depth is very different from other estimates, reduce it
      if (validDepths.length >= 2) {
        final sorted = List<double>.from(validDepths)..sort();
        final median = sorted[sorted.length ~/ 2];
        final deviation = (estimatedDepth - median).abs() / (median + 0.1);
        
        if (deviation > 0.5) {
          // Large deviation - blend with median
          estimatedDepth = (estimatedDepth * 0.4) + (median * 0.6);
        }
      }
    }
    
    // Temporal smoothing using tracking ID with exponential moving average
    if (trackingId != null) {
      if (!_depthBuffer.containsKey(trackingId)) {
        _depthBuffer[trackingId] = [];
      }
      
      final buffer = _depthBuffer[trackingId]!;
      buffer.add(estimatedDepth);
      
      // Keep only last 8 measurements for better smoothing
      if (buffer.length > 8) {
        buffer.removeAt(0);
      }
      
      // Use weighted median or exponential moving average
      if (buffer.length >= 5) {
        // Use median for stability, but weight recent measurements more
        final sorted = List<double>.from(buffer)..sort();
        final median = sorted[buffer.length ~/ 2];
        
        // Exponential moving average with median as anchor
        final alpha = 0.3; // Smoothing factor
        final previousDepth = _depthHistory[trackingId] ?? estimatedDepth;
        estimatedDepth = (alpha * estimatedDepth) + ((1 - alpha) * previousDepth);
        
        // Blend with median to reduce outliers
        final medianDeviation = (estimatedDepth - median).abs() / (median + 0.1);
        if (medianDeviation > 0.3) {
          estimatedDepth = (estimatedDepth * 0.6) + (median * 0.4);
        }
      } else if (buffer.length >= 3) {
        // Use median for small buffers
        final sorted = List<double>.from(buffer)..sort();
        estimatedDepth = sorted[buffer.length ~/ 2];
      } else if (buffer.length > 1) {
        // Use average for very small buffers
        estimatedDepth = buffer.reduce((a, b) => a + b) / buffer.length;
      }
      
      _depthHistory[trackingId] = estimatedDepth;
    }
    
    // Final validation and clamping
    estimatedDepth = estimatedDepth.clamp(0.3, 20.0);
    
    return estimatedDepth;
  }

  /// Extract corner features using FAST-like detector from grayscale frame
  Future<void> _extractCornerFeatures(CameraImage image) async {
    try {
      // Process asynchronously to avoid blocking UI
      await Future(() async {
        // Convert camera image to grayscale
        final grayscaleImage = _cameraImageToGrayscale(image);
        if (grayscaleImage == null) {
          _isExtractingFeatures = false;
          return;
        }
        
        // Extract FAST corners (optimized)
        final corners = _detectFASTCorners(grayscaleImage, image.width, image.height);
        
        // Limit features for performance
        final limitedCorners = corners.length > 150 
            ? corners.sublist(0, 150) 
            : corners;
        
        // Calculate depth for each corner feature
        final imageSize = Size(image.width.toDouble(), image.height.toDouble());
        final featuresWithDepth = <FeaturePoint>[];
        for (final corner in limitedCorners) {
          // Estimate depth for corner feature
          final depth = _estimateFeatureDepth(corner, imageSize);
          featuresWithDepth.add(FeaturePoint(
            position: corner,
            depth: depth,
            type: FeatureType.environment, // Will be classified later
          ));
        }
        
        // Classify features as environment (green) or obstacle (red) based on clustering
        final classifiedFeatures = _classifyFeatures(featuresWithDepth);
        
        // Update features immediately for better tracking
        if (mounted) {
          setState(() {
            _features = classifiedFeatures;
          });
        }
      });
    } catch (e) {
      debugPrint('Error extracting corner features: $e');
    } finally {
      _isExtractingFeatures = false;
    }
  }
  
  /// Convert camera image to grayscale
  img.Image? _cameraImageToGrayscale(CameraImage cameraImage) {
    try {
      // Convert YUV420 to grayscale (Y plane is already grayscale)
      final yPlane = cameraImage.planes[0];
      final width = cameraImage.width;
      final height = cameraImage.height;
      
      // Create grayscale image from Y plane
      final grayscale = img.Image(width: width, height: height);
      
      for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
          final index = y * yPlane.bytesPerRow + x;
          if (index < yPlane.bytes.length) {
            final grayValue = yPlane.bytes[index];
            grayscale.setPixel(x, y, img.ColorRgb8(grayValue, grayValue, grayValue));
          }
        }
      }
      
      return grayscale;
    } catch (e) {
      debugPrint('Error converting to grayscale: $e');
      return null;
    }
  }
  
  /// FAST corner detection algorithm - optimized for performance and accuracy
  List<Offset> _detectFASTCorners(img.Image grayscale, int width, int height) {
    final corners = <Offset>[];
    const int threshold = 20; // Lower threshold for more features
    const int minContiguous = 9; // Minimum contiguous pixels for corner
    const int pixelSkip = 1; // Process every pixel for better feature density
    const int maxFeatures = 300; // Increased max features for better tracking
    
    // FAST-9: Check 16 pixels in a circle around each pixel
    final circleOffsets = [
      Offset(0, -3), Offset(1, -3), Offset(2, -2), Offset(3, -1),
      Offset(3, 0), Offset(3, 1), Offset(2, 2), Offset(1, 3),
      Offset(0, 3), Offset(-1, 3), Offset(-2, 2), Offset(-3, 1),
      Offset(-3, 0), Offset(-3, -1), Offset(-2, -2), Offset(-1, -3),
    ];
    
    // Skip border pixels (radius = 3) and process every Nth pixel
    for (int y = 3; y < height - 3; y += pixelSkip) {
      for (int x = 3; x < width - 3; x += pixelSkip) {
        if (corners.length >= maxFeatures) break;
        
        final centerIntensity = _getPixelIntensity(grayscale, x, y);
        
        // Quick rejection: check if center is significantly different from neighbors
        final topIntensity = _getPixelIntensity(grayscale, x, y - 3);
        final bottomIntensity = _getPixelIntensity(grayscale, x, y + 3);
        final leftIntensity = _getPixelIntensity(grayscale, x - 3, y);
        final rightIntensity = _getPixelIntensity(grayscale, x + 3, y);
        
        final avgNeighbor = (topIntensity + bottomIntensity + leftIntensity + rightIntensity) ~/ 4;
        if ((centerIntensity - avgNeighbor).abs() < threshold ~/ 2) {
          continue; // Skip uniform regions
        }
        
        // Check if pixel is a corner candidate
        int brighter = 0;
        int darker = 0;
        
        for (final offset in circleOffsets) {
          final px = (x + offset.dx).round();
          final py = (y + offset.dy).round();
          final intensity = _getPixelIntensity(grayscale, px, py);
          
          if (intensity > centerIntensity + threshold) {
            brighter++;
          } else if (intensity < centerIntensity - threshold) {
            darker++;
          }
        }
        
        // Corner if at least 9 contiguous pixels are brighter or darker
        if (brighter >= minContiguous || darker >= minContiguous) {
          corners.add(Offset(x.toDouble(), y.toDouble()));
        }
      }
      if (corners.length >= maxFeatures) break;
    }
    
    // Non-maximum suppression with larger distance for better spacing
    return _nonMaximumSuppression(corners, 12.0);
  }
  
  /// Get pixel intensity from grayscale image
  int _getPixelIntensity(img.Image image, int x, int y) {
    if (x < 0 || x >= image.width || y < 0 || y >= image.height) {
      return 0;
    }
    final pixel = image.getPixel(x, y);
    return pixel.r.toInt(); // Grayscale, so R=G=B
  }
  
  /// Non-maximum suppression to remove nearby corners
  List<Offset> _nonMaximumSuppression(List<Offset> corners, double minDistance) {
    if (corners.isEmpty) return [];
    
    final suppressed = <Offset>[];
    final used = List<bool>.filled(corners.length, false);
    
    for (int i = 0; i < corners.length; i++) {
      if (used[i]) continue;
      
      suppressed.add(corners[i]);
      used[i] = true;
      
      // Mark nearby corners as used
      for (int j = i + 1; j < corners.length; j++) {
        if (used[j]) continue;
        final distance = (corners[i] - corners[j]).distance;
        if (distance < minDistance) {
          used[j] = true;
        }
      }
    }
    
    return suppressed;
  }
  
  /// Estimate depth for a corner feature - enhanced with feature analysis
  double _estimateFeatureDepth(Offset position, Size imageSize) {
    if (_focalLengthPixels == null || _imageSize == null) {
      return 2.5; // Default fallback
    }
    
    final focalLengthPixels = _focalLengthPixels!;
    
    // Use perspective-based depth estimation with improved ground plane model
    final relativeY = position.dy / imageSize.height;
    
    // Distance from image center
    final centerX = imageSize.width / 2;
    final centerY = imageSize.height / 2;
    final distanceFromCenter = sqrt(
      pow(position.dx - centerX, 2) + pow(position.dy - centerY, 2)
    );
    final maxDistance = sqrt(pow(imageSize.width / 2, 2) + pow(imageSize.height / 2, 2));
    final normalizedDistance = distanceFromCenter / maxDistance;
    
    // Improved ground plane depth model
    // Features lower in frame are closer (assuming camera is held at ~1.5m height)
    // Depth = base_distance / (1 - vertical_position_factor)
    final verticalFactor = relativeY * 0.6; // 0.6 accounts for camera tilt
    double baseDepth = 1.2 / (1.0 - verticalFactor + 0.1); // Range: ~1.2m to ~4m
    
    // Adjust for horizontal position (perspective correction)
    // Features at edges appear further due to perspective
    baseDepth *= (1.0 + normalizedDistance * 0.15);
    
    // Use feature density in local area for depth refinement
    // Dense features are typically closer (more detail visible)
    final localFeatureDensity = _calculateLocalFeatureDensity(position, imageSize);
    if (localFeatureDensity > 0) {
      // Higher density = closer (more features per area)
      final densityFactor = (localFeatureDensity / 10.0).clamp(0.7, 1.3);
      baseDepth /= densityFactor;
    }
    
    // Use focal length for validation
    final featureSize = 0.08; // 8cm typical corner
    final pixelSize = 1.0;
    final focalBasedDepth = (focalLengthPixels * featureSize) / (pixelSize * 120);
    
    // Weighted combination with validation
    double estimatedDepth = (baseDepth * 0.7) + (focalBasedDepth * 0.3);
    
    // Apply outlier rejection
    if (estimatedDepth < 0.3 || estimatedDepth > 10.0) {
      estimatedDepth = 2.5; // Fallback for outliers
    }
    
    return estimatedDepth.clamp(0.4, 8.0);
  }
  
  /// Calculate local feature density around a position
  double _calculateLocalFeatureDensity(Offset position, Size imageSize) {
    if (_features.isEmpty) return 0.0;
    
    const double radius = 30.0; // pixels
    int count = 0;
    
    for (final feature in _features) {
      final distance = (feature.position - position).distance;
      if (distance < radius) {
        count++;
      }
    }
    
    return count.toDouble();
  }
  
  /// Classify features as environment (green) or obstacle (red) based on clustering
  List<FeaturePoint> _classifyFeatures(List<FeaturePoint> features) {
    if (features.isEmpty) return [];
    
    // Improved clustering parameters
    const double spatialThreshold = 40.0; // pixels - increased for better grouping
    const double depthThreshold = 0.8; // meters - tighter depth similarity
    
    final clusters = <List<FeaturePoint>>[];
    final assigned = List<bool>.filled(features.length, false);
    
    // DBSCAN-like clustering with minimum cluster size
    for (int i = 0; i < features.length; i++) {
      if (assigned[i]) continue;
      
      final cluster = <FeaturePoint>[features[i]];
      assigned[i] = true;
      
      // Find nearby features recursively
      _expandCluster(features, i, cluster, assigned, spatialThreshold, depthThreshold);
      
      // Only keep clusters with minimum size (reduces noise)
      if (cluster.length >= 3) {
        clusters.add(cluster);
      }
    }
    
    // Classify clusters with improved logic
    final classifiedFeatures = <FeaturePoint>[];
    for (final cluster in clusters) {
      final clusterSize = cluster.length;
      final avgDepth = cluster.map((f) => f.depth).reduce((a, b) => a + b) / cluster.length;
      
      // Calculate cluster density (features per unit area)
      double minX = double.infinity, maxX = -double.infinity;
      double minY = double.infinity, maxY = -double.infinity;
      for (final f in cluster) {
        minX = min(minX, f.position.dx);
        maxX = max(maxX, f.position.dx);
        minY = min(minY, f.position.dy);
        maxY = max(maxY, f.position.dy);
      }
      final clusterArea = (maxX - minX) * (maxY - minY);
      final density = clusterSize / (clusterArea + 1.0); // Features per pixel²
      
      // Improved classification:
      // Obstacles: Dense clusters (high density) with similar depth, close to camera
      // Environment: Sparse clusters or single features, distributed
      final isObstacle = density > 0.15 && // High density
          clusterSize >= 8 && // At least 8 features
          avgDepth < 4.5 && // Close to camera
          (maxX - minX) < 150 && (maxY - minY) < 150; // Compact cluster
      
      for (final feature in cluster) {
        classifiedFeatures.add(FeaturePoint(
          position: feature.position,
          depth: feature.depth,
          type: isObstacle ? FeatureType.obstacle : FeatureType.environment,
        ));
      }
    }
    
    // Add unclustered features as environment (distributed, safe)
    for (int i = 0; i < features.length; i++) {
      if (!assigned[i]) {
        classifiedFeatures.add(FeaturePoint(
          position: features[i].position,
          depth: features[i].depth,
          type: FeatureType.environment,
        ));
      }
    }
    
    return classifiedFeatures;
  }
  
  /// Expand cluster recursively (DBSCAN-like)
  void _expandCluster(
    List<FeaturePoint> features,
    int index,
    List<FeaturePoint> cluster,
    List<bool> assigned,
    double spatialThreshold,
    double depthThreshold,
  ) {
    for (int j = 0; j < features.length; j++) {
      if (assigned[j] || j == index) continue;
      
      final distance = (features[index].position - features[j].position).distance;
      final depthDiff = (features[index].depth - features[j].depth).abs();
      
      if (distance < spatialThreshold && depthDiff < depthThreshold) {
        cluster.add(features[j]);
        assigned[j] = true;
        // Recursively expand from this point
        _expandCluster(features, j, cluster, assigned, spatialThreshold, depthThreshold);
      }
    }
  }

  void _resetSLAM() {
    setState(() {
      _slamPath.clear();
      _slamPath.add(Offset.zero);
      _slamX = 0.0;
      _slamY = 0.0;
      _slamYaw = 0.0;
      _slamVx = 0.0;
      _slamVy = 0.0;
      _mapAnchors.clear();
      _keyframePositions.clear();
      _keyframePositions.add(Offset.zero);
      _landmarks.clear();
      _features.clear();
      _depthHistory.clear();
      _depthBuffer.clear();
      _featurePositions.clear();
    });
  }

  @override
  void dispose() {
    _accelSub?.cancel();
    _gyroSub?.cancel();
    _slamTimer?.cancel();
    _cameraController?.dispose();
    _objectDetector?.close();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    if (!_isInitialized || _cameraController == null) {
      return Scaffold(
        appBar: AppBar(title: const Text('SLAM Navigation')),
        body: const Center(
          child: CircularProgressIndicator(),
        ),
      );
    }

    return Scaffold(
      appBar: AppBar(title: const Text('SLAM Navigation')),
      floatingActionButton: FloatingActionButton(
        onPressed: _resetSLAM,
        child: const Icon(Icons.refresh),
      ),
      body: Stack(
        children: [
          // Camera preview
          SizedBox.expand(
            child: CameraPreview(_cameraController!),
          ),
          
          // Feature points and landmark overlay
          LayoutBuilder(
            builder: (context, constraints) {
              final imageSize = Size(
                _cameraController!.value.previewSize?.height ?? constraints.maxHeight,
                _cameraController!.value.previewSize?.width ?? constraints.maxWidth,
              );
              return CustomPaint(
                painter: FeaturePainter(
                  features: _features,
                  landmarks: _landmarks,
                  imageSize: imageSize,
                ),
                child: Container(),
              );
            },
          ),
          
          // SLAM map visualization with directional anchors
          Positioned(
            top: 10,
            right: 10,
            child: Container(
              width: 250,
              height: 250,
              decoration: BoxDecoration(
                color: Colors.black.withValues(alpha: 0.8),
                borderRadius: BorderRadius.circular(8),
                border: Border.all(color: Colors.white24, width: 1),
              ),
              child: CustomPaint(
                painter: SLAMMapPainter(
                  path: _slamPath,
                  anchors: _mapAnchors,
                  currentPosition: Offset(_slamX, -_slamY),
                  currentHeading: _slamYaw,
                ),
              ),
            ),
          ),
          
          // Debug info
          Positioned(
            bottom: 10,
            left: 10,
            child: Container(
              padding: const EdgeInsets.all(8),
              decoration: BoxDecoration(
                color: Colors.black.withValues(alpha: 0.6),
                borderRadius: BorderRadius.circular(8),
              ),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                mainAxisSize: MainAxisSize.min,
                children: [
                  const Text(
                    'SLAM STATUS',
                    style: TextStyle(
                      color: Colors.white,
                      fontWeight: FontWeight.bold,
                    ),
                  ),
                  const SizedBox(height: 5),
                  Text(
                    'Landmarks: ${_landmarks.length} | Features: ${_features.length}',
                    style: const TextStyle(color: Colors.lightGreen),
                  ),
                  Text(
                    'Environment: ${_features.where((f) => f.type == FeatureType.environment).length}',
                    style: const TextStyle(color: Colors.green, fontSize: 11),
                  ),
                  Text(
                    'Obstacles: ${_features.where((f) => f.type == FeatureType.obstacle).length}',
                    style: const TextStyle(color: Colors.red, fontSize: 11),
                  ),
                  if (_landmarks.isNotEmpty) ...[
                    const SizedBox(height: 5),
                    const Text(
                      'Object Depths:',
                      style: TextStyle(
                        color: Colors.yellow,
                        fontWeight: FontWeight.bold,
                      ),
                    ),
                    ..._landmarks.asMap().entries.map((entry) {
                      final idx = entry.key;
                      final landmark = entry.value;
                      return Text(
                        '  Object ${idx + 1}: ${landmark.depth.toStringAsFixed(2)} m',
                        style: const TextStyle(color: Colors.white, fontSize: 11),
                      );
                    }),
                  ],
                  const SizedBox(height: 5),
                  const Divider(color: Colors.white54),
                  Text(
                    'SLAM Navigation',
                    style: const TextStyle(
                      color: Colors.yellow,
                      fontWeight: FontWeight.bold,
                    ),
                  ),
                  Text(
                    'Position: X: ${_slamX.toStringAsFixed(2)}m, Y: ${_slamY.toStringAsFixed(2)}m',
                    style: const TextStyle(color: Colors.white, fontSize: 11),
                  ),
                  Text(
                    'Heading: ${(_slamYaw * 180 / pi).toStringAsFixed(1)}°',
                    style: const TextStyle(color: Colors.white, fontSize: 11),
                  ),
                  Text(
                    'Velocity: ${sqrt(_slamVx * _slamVx + _slamVy * _slamVy).toStringAsFixed(2)} m/s',
                    style: const TextStyle(color: Colors.white, fontSize: 11),
                  ),
                  Text(
                    'Anchors: ${_mapAnchors.length} | Path: ${_slamPath.length}',
                    style: const TextStyle(color: Colors.white, fontSize: 11),
                  ),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }
}

class DetectedLandmark {
  final Rect boundingBox;
  final int? trackingId;
  final double depth; // Distance in meters

  DetectedLandmark({
    required this.boundingBox,
    this.trackingId,
    required this.depth,
  });
}

enum FeatureType {
  environment, // Green - safe to go
  obstacle,   // Red - objects/things
}

class FeaturePoint {
  final Offset position;
  final double depth;
  final FeatureType type;

  FeaturePoint({
    required this.position,
    required this.depth,
    required this.type,
  });
}

class FeaturePainter extends CustomPainter {
  final List<FeaturePoint> features;
  final List<DetectedLandmark> landmarks;
  final Size imageSize;

  FeaturePainter({
    required this.features,
    required this.landmarks,
    required this.imageSize,
  });

  @override
  void paint(Canvas canvas, Size size) {
    final scaleX = size.width / imageSize.width;
    final scaleY = size.height / imageSize.height;

    // Draw feature points first (corner features)
    for (final feature in features) {
      final position = Offset(
        feature.position.dx * scaleX,
        feature.position.dy * scaleY,
      );
      
      // Color based on feature type
      final Paint featurePaint = Paint()
        ..color = feature.type == FeatureType.environment 
            ? Colors.green 
            : Colors.red
        ..style = PaintingStyle.fill;
      
      // Draw feature point as small circle (more visible)
      canvas.drawCircle(position, 3.0, featurePaint);
      
      // Draw depth text for obstacles (red features)
      if (feature.type == FeatureType.obstacle) {
        final depthText = '${feature.depth.toStringAsFixed(1)}m';
        final depthTextPainter = TextPainter(
          text: TextSpan(
            text: depthText,
            style: TextStyle(
              color: Colors.white,
              fontSize: 8,
              fontWeight: FontWeight.bold,
              shadows: const [
                Shadow(
                  color: Colors.black,
                  blurRadius: 2.0,
                  offset: Offset(1, 1),
                ),
              ],
            ),
          ),
          textDirection: TextDirection.ltr,
        );
        depthTextPainter.layout();
        depthTextPainter.paint(
          canvas,
          Offset(position.dx - depthTextPainter.width / 2, position.dy - 12),
        );
      }
    }

    // Draw landmark bounding boxes
    final Paint landmarkPaint = Paint()
      ..color = Colors.green
      ..style = PaintingStyle.stroke
      ..strokeWidth = 2.0;

    final Paint centerPaint = Paint()
      ..color = Colors.red
      ..style = PaintingStyle.fill;

    for (final landmark in landmarks) {
      final rect = Rect.fromLTWH(
        landmark.boundingBox.left * scaleX,
        landmark.boundingBox.top * scaleY,
        landmark.boundingBox.width * scaleX,
        landmark.boundingBox.height * scaleY,
      );

      // Draw bounding box
      canvas.drawRect(rect, landmarkPaint);

      // Draw center point (landmark position)
      final center = Offset(
        rect.left + rect.width / 2,
        rect.top + rect.height / 2,
      );
      canvas.drawCircle(center, 5.0, centerPaint);

      // Draw depth information
      final depthText = '${landmark.depth.toStringAsFixed(2)} m';
      final depthTextPainter = TextPainter(
        text: TextSpan(
          text: depthText,
          style: const TextStyle(
            color: Colors.cyan,
            fontSize: 14,
            fontWeight: FontWeight.bold,
            shadows: [
              Shadow(
                color: Colors.black,
                blurRadius: 3.0,
                offset: Offset(1, 1),
              ),
            ],
          ),
        ),
        textDirection: TextDirection.ltr,
      );
      depthTextPainter.layout();
      depthTextPainter.paint(
        canvas,
        Offset(
          rect.left + rect.width / 2 - depthTextPainter.width / 2,
          rect.top - 20,
        ),
      );

      // Draw tracking ID if available (below depth)
      if (landmark.trackingId != null) {
        final idTextPainter = TextPainter(
          text: TextSpan(
            text: 'ID: ${landmark.trackingId}',
            style: const TextStyle(
              color: Colors.yellow,
              fontSize: 11,
              fontWeight: FontWeight.bold,
              shadows: [
                Shadow(
                  color: Colors.black,
                  blurRadius: 2.0,
                  offset: Offset(1, 1),
                ),
              ],
            ),
          ),
          textDirection: TextDirection.ltr,
        );
        idTextPainter.layout();
        idTextPainter.paint(
          canvas,
          Offset(
            rect.left + rect.width / 2 - idTextPainter.width / 2,
            rect.top - 35,
          ),
        );
      }
    }
  }

  @override
  bool shouldRepaint(covariant FeaturePainter oldDelegate) {
    if (features.length != oldDelegate.features.length ||
        landmarks.length != oldDelegate.landmarks.length) {
      return true;
    }
    // Also repaint if depths changed
    for (int i = 0; i < landmarks.length; i++) {
      if (i >= oldDelegate.landmarks.length ||
          landmarks[i].depth != oldDelegate.landmarks[i].depth) {
        return true;
      }
    }
    // Check if features changed
    for (int i = 0; i < features.length; i++) {
      if (i >= oldDelegate.features.length ||
          features[i].type != oldDelegate.features[i].type ||
          features[i].depth != oldDelegate.features[i].depth) {
        return true;
      }
    }
    return false;
  }
}

class MapAnchor {
  final Offset position;
  final double heading; // Absolute heading when anchor was created (in world frame)
  final DateTime timestamp;

  MapAnchor({
    required this.position,
    required this.heading,
    required this.timestamp,
  });
  
  // Get relative orientation for display (how to draw arrow relative to current view)
  double getRelativeOrientation(double currentHeading) {
    // Return absolute heading - anchors always point in their original direction
    return heading;
  }
}

class SLAMMapPainter extends CustomPainter {
  final List<Offset> path;
  final List<MapAnchor> anchors;
  final Offset currentPosition;
  final double currentHeading;

  SLAMMapPainter({
    required this.path,
    required this.anchors,
    required this.currentPosition,
    required this.currentHeading,
  });

  @override
  void paint(Canvas canvas, Size size) {
    // Center the map on current position
    canvas.translate(size.width / 2, size.height / 2);

    // Calculate scale based on path extent
    double maxExtent = 1.0;
    if (path.isNotEmpty) {
      for (final point in path) {
        final relX = (point.dx - currentPosition.dx).abs();
        final relY = (point.dy - currentPosition.dy).abs();
        if (relX > maxExtent) maxExtent = relX;
        if (relY > maxExtent) maxExtent = relY;
      }
    }
    
    // Add anchor positions to extent calculation
    for (final anchor in anchors) {
      final relX = (anchor.position.dx - currentPosition.dx).abs();
      final relY = (anchor.position.dy - currentPosition.dy).abs();
      if (relX > maxExtent) maxExtent = relX;
      if (relY > maxExtent) maxExtent = relY;
    }

    if (maxExtent < 0.5) maxExtent = 0.5;

    final double scale = (min(size.width, size.height) * 0.4) / maxExtent;

    // Draw grid
    _drawGrid(canvas, size, scale);

    // Draw path
    if (path.isNotEmpty) {
      final pathPaint = Paint()
        ..color = Colors.blue.withValues(alpha: 0.6)
        ..style = PaintingStyle.stroke
        ..strokeWidth = 2.0;

      final Path p = Path();
      final firstPoint = Offset(
        (path.first.dx - currentPosition.dx) * scale,
        (path.first.dy - currentPosition.dy) * scale,
      );
      p.moveTo(firstPoint.dx, firstPoint.dy);

      for (final point in path.skip(1)) {
        final scaledPoint = Offset(
          (point.dx - currentPosition.dx) * scale,
          (point.dy - currentPosition.dy) * scale,
        );
        p.lineTo(scaledPoint.dx, scaledPoint.dy);
      }

      canvas.drawPath(p, pathPaint);
    }

    // Draw map anchors with directional arrows
    // Limit anchors drawn for performance
    final visibleAnchors = anchors.where((anchor) {
      final anchorPos = Offset(
        (anchor.position.dx - currentPosition.dx) * scale,
        (anchor.position.dy - currentPosition.dy) * scale,
      );
      return anchorPos.dx.abs() < size.width / 2 && anchorPos.dy.abs() < size.height / 2;
    }).take(50).toList(); // Limit to 50 anchors for performance
    
    for (final anchor in visibleAnchors) {
      final anchorPos = Offset(
        (anchor.position.dx - currentPosition.dx) * scale,
        (anchor.position.dy - currentPosition.dy) * scale,
      );

      // Calculate relative heading for display
      // Anchor heading is absolute, so subtract current heading to get relative direction
      // This makes anchors rotate correctly when phone rotates
      double relativeHeading = anchor.heading - currentHeading;
      
      // Normalize to -π to π
      while (relativeHeading > pi) {
        relativeHeading -= 2 * pi;
      }
      while (relativeHeading < -pi) {
        relativeHeading += 2 * pi;
      }
      
      _drawDirectionalAnchor(canvas, anchorPos, relativeHeading);
    }

    // Draw current position with heading arrow
    // Rotate the entire canvas to show current heading, then draw arrow pointing up
    canvas.save();
    canvas.rotate(-currentHeading); // Rotate canvas to show current heading
    _drawCurrentPosition(canvas, 0.0); // Draw arrow pointing up (forward)
    canvas.restore();
  }

  void _drawGrid(Canvas canvas, Size size, double scale) {
    final gridPaint = Paint()
      ..color = Colors.white.withValues(alpha: 0.1)
      ..style = PaintingStyle.stroke
      ..strokeWidth = 0.5;

    const double gridSpacing = 1.0; // 1 meter grid
    final double gridSpacingPixels = gridSpacing * scale;

    // Draw vertical lines
    for (double x = -size.width; x < size.width; x += gridSpacingPixels) {
      canvas.drawLine(Offset(x, -size.height), Offset(x, size.height), gridPaint);
    }

    // Draw horizontal lines
    for (double y = -size.height; y < size.height; y += gridSpacingPixels) {
      canvas.drawLine(Offset(-size.width, y), Offset(size.width, y), gridPaint);
    }
  }

  void _drawDirectionalAnchor(Canvas canvas, Offset position, double relativeHeading) {
    // Draw anchor point
    final anchorPaint = Paint()
      ..color = Colors.cyan.withValues(alpha: 0.7)
      ..style = PaintingStyle.fill;
    
    canvas.drawCircle(position, 3.0, anchorPaint);

    // Draw directional arrow
    final arrowLength = 8.0;
    final arrowPaint = Paint()
      ..color = Colors.cyan
      ..style = PaintingStyle.stroke
      ..strokeWidth = 1.5
      ..strokeCap = StrokeCap.round;

    final arrowEnd = Offset(
      position.dx + cos(relativeHeading) * arrowLength,
      position.dy + sin(relativeHeading) * arrowLength,
    );

    canvas.drawLine(position, arrowEnd, arrowPaint);

    // Draw arrowhead
    final arrowHeadSize = 4.0;
    final arrowHead1 = Offset(
      arrowEnd.dx - cos(relativeHeading - 2.5) * arrowHeadSize,
      arrowEnd.dy - sin(relativeHeading - 2.5) * arrowHeadSize,
    );
    final arrowHead2 = Offset(
      arrowEnd.dx - cos(relativeHeading + 2.5) * arrowHeadSize,
      arrowEnd.dy - sin(relativeHeading + 2.5) * arrowHeadSize,
    );

    final arrowHeadPath = Path()
      ..moveTo(arrowEnd.dx, arrowEnd.dy)
      ..lineTo(arrowHead1.dx, arrowHead1.dy)
      ..lineTo(arrowHead2.dx, arrowHead2.dy)
      ..close();

    final arrowHeadPaint = Paint()
      ..color = Colors.cyan
      ..style = PaintingStyle.fill;

    canvas.drawPath(arrowHeadPath, arrowHeadPaint);
  }

  void _drawCurrentPosition(Canvas canvas, double heading) {
    // Draw current position (always at center)
    final currentPosPaint = Paint()
      ..color = Colors.red
      ..style = PaintingStyle.fill;

    canvas.drawCircle(Offset.zero, 6.0, currentPosPaint);

    // Draw heading indicator circle (shows rotation)
    final headingCirclePaint = Paint()
      ..color = Colors.red.withValues(alpha: 0.3)
      ..style = PaintingStyle.stroke
      ..strokeWidth = 2.0;

    canvas.drawCircle(Offset.zero, 10.0, headingCirclePaint);

    // Draw heading arrow pointing forward (up = 0° in vertical phone)
    // The arrow always points "up" (forward direction)
    // Anchors rotate around this fixed reference
    final arrowLength = 12.0;
    final arrowPaint = Paint()
      ..color = Colors.red
      ..style = PaintingStyle.stroke
      ..strokeWidth = 2.5
      ..strokeCap = StrokeCap.round;

    // Arrow points up (forward direction in vertical phone)
    final arrowEnd = Offset(0.0, -arrowLength);

    canvas.drawLine(Offset.zero, arrowEnd, arrowPaint);

    // Draw arrowhead
    final arrowHeadSize = 5.0;
    final arrowHead1 = Offset(-arrowHeadSize, -arrowLength + arrowHeadSize);
    final arrowHead2 = Offset(arrowHeadSize, -arrowLength + arrowHeadSize);

    final arrowHeadPath = Path()
      ..moveTo(arrowEnd.dx, arrowEnd.dy)
      ..lineTo(arrowHead1.dx, arrowHead1.dy)
      ..lineTo(arrowHead2.dx, arrowHead2.dy)
      ..close();

    final arrowHeadPaint = Paint()
      ..color = Colors.red
      ..style = PaintingStyle.fill;

    canvas.drawPath(arrowHeadPath, arrowHeadPaint);
  }

  @override
  bool shouldRepaint(covariant SLAMMapPainter oldDelegate) {
    return path.length != oldDelegate.path.length ||
        anchors.length != oldDelegate.anchors.length ||
        currentPosition != oldDelegate.currentPosition ||
        currentHeading != oldDelegate.currentHeading;
  }
}