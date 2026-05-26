#include <WiFi.h>
#include <WebServer.h>
#include <HardwareSerial.h>
#include <TinyGPS++.h>
#include <ESP32Servo.h>
#include <OneWire.h>
#include <DallasTemperature.h>
#include <ArduinoJson.h>
#include <math.h>

// ===== FUNCTION PROTOTYPES ===== //
void handleHome();
void handleData();
void handleSetDestination();
void handleStop();
void handleMode();
void handleManualControl();
void handleDownloadData();
void handleClearData();
void handleGetHistory();
void updateGPS();
void moveForward();
void moveBackward();
void turnRight();
void turnLeft();
void stopMotors();
void navigateToDestination();
float normalizeAngle(float angle);
void obstacleAvoidance();
int getDistance();
void scanArea();
void avoidObstacle();
void updateRadar();
void manualControl();
void printGPSInfo();
void readSensors();
void checkFireConditions();
String getFireStatus();
float calculateFireRiskRF(float temp, int flame, float humidity, float prevRisk);
void trainRandomForest();
float randomForestPredict(float features[]);
void logDataToMemory();
String generateCSVData();
void addToHistory();
void updateRandomForestModel();

// ===== RANDOM FOREST STRUCTURES ===== //
#define NUM_TREES 10
#define NUM_FEATURES 4  // temperature, flame_value, humidity, previous_risk
#define MAX_DEPTH 6

struct TreeNode {
  int featureIndex;
  float threshold;
  float value;
  TreeNode* left;
  TreeNode* right;
  bool isLeaf;
};

struct DecisionTree {
  TreeNode* root;
};

struct TrainingSample {
  float features[NUM_FEATURES];
  float label;  // fire risk score (0-100)
};

// Global Random Forest
DecisionTree forest[NUM_TREES];
TrainingSample trainingData[200];
int trainingDataCount = 0;
float featureMeans[NUM_FEATURES] = {25.0, 2000.0, 45.0, 30.0};
float featureStds[NUM_FEATURES] = {15.0, 1000.0, 20.0, 25.0};
float previousRiskScore = 0;
unsigned long lastModelUpdate = 0;
const int MODEL_UPDATE_INTERVAL = 30000; // Update model every 30 seconds

// ===== PIN DEFINITIONS ===== //
// Motor Pins
#define ENA 13
#define IN1 12
#define IN2 14
#define IN3 27
#define IN4 26
#define ENB 25

// Ultrasonic Sensor Pins
#define TRIG_PIN 32
#define ECHO_PIN 33

// Servo Motor Pin
#define SERVO_PIN 15

// Single Flame Sensor (Analog)
#define FLAME_SENSOR 34

// DS18B20 Temperature Sensor Pin
#define ONE_WIRE_BUS 4

// GPS Pins - Using HardwareSerial 2 (RX2=16, TX2=17)
#define GPS_RX_PIN 16
#define GPS_TX_PIN 17

// ===== OBJECT INITIALIZATION ===== //
HardwareSerial gpsSerial(2);
TinyGPSPlus gps;
WebServer server(80);
Servo obstacleServo;
OneWire oneWire(ONE_WIRE_BUS);
DallasTemperature sensors(&oneWire);

const char* ssid = "S24";
const char* password = "viba1234";

// ===== GPS DATA VARIABLES ===== //
float currentLat = 0.0;
float currentLng = 0.0;
float currentSpeed = 0.0;
float currentCourse = 0.0;
int currentSatellites = 0;
float currentAltitude = 0.0;
float currentHDOP = 0.0;
String currentDirection = "N/A";
String gpsTime = "--:--:--";
String gpsDate = "--/--/----";
unsigned long lastGPSUpdate = 0;
bool gpsValid = false;

// ===== SENSOR DATA VARIABLES ===== //
float temperatureC = 25.0;
int flameValue = 4095;
int obstacleDistance = 0;
float humidity = 45.0;

// ===== FIRE RISK ASSESSMENT (Random Forest) ===== //
String fireRiskLevel = "LOW";
float fireRiskScore = 0;
bool fireDetected = false;
String fireIntensity = "NONE";

// ===== HEAT MAP COLORS ===== //
String getTemperatureColor(float temp);

// ===== DATA LOGGING ===== //
struct LogEntry {
  unsigned long timestamp;
  float temperature;
  int flameValue;
  int distance;
  float lat;
  float lng;
  float speed;
  int satellites;
  String fireRisk;
  float humidity;
  float riskScore;
  String time;
  String date;
};

#define MAX_LOG_ENTRIES 500
LogEntry logBuffer[MAX_LOG_ENTRIES];
int logIndex = 0;
unsigned long lastLogTime = 0;
const int LOG_INTERVAL = 2000;

// ===== HISTORY DATA ===== //
struct HistoryPoint {
  unsigned long timestamp;
  float temperature;
  int flameValue;
  int distance;
  float riskScore;
};

#define MAX_HISTORY_POINTS 100
HistoryPoint historyBuffer[MAX_HISTORY_POINTS];
int historyIndex = 0;

// ===== ALERT SYSTEM ===== //
struct Alert {
  String type;
  String message;
  unsigned long timestamp;
  float temperature;
  int flameValue;
  float lat;
  float lng;
  float riskScore;
  String time;
};

#define MAX_ALERTS 50
Alert alerts[MAX_ALERTS];
int alertCount = 0;
unsigned long lastAlertTime = 0;
const int ALERT_COOLDOWN = 3000;

// ===== ROBOT STATE ===== //
float targetLat = 0, targetLng = 0;
bool hasDestination = false;
bool destinationReached = false;

enum RobotMode { MANUAL, AUTO };
RobotMode currentMode = MANUAL;
String modeStr = "MANUAL";

// ===== OBSTACLE AVOIDANCE ===== //
bool obstacleDetected = false;
const int OBSTACLE_DISTANCE = 30;
const int CLEAR_DISTANCE = 50;

// ===== RADAR DATA ===== //
struct RadarPoint {
  int angle;
  int distance;
  bool detected;
};

#define NUM_RADAR_POINTS 18
RadarPoint radarPoints[NUM_RADAR_POINTS];
int currentScanAngle = 90;
bool scanningDirection = true;
unsigned long lastScanTime = 0;
const int SCAN_DELAY = 100;

// ===== MANUAL CONTROL ===== //
bool manualForward = false;
bool manualBackward = false;
bool manualLeft = false;
bool manualRight = false;

// ===== SYSTEM VARIABLES ===== //
String ipAddress = "Connecting...";
unsigned long startTime = 0;

// ===== RANDOM FOREST HELPER FUNCTIONS ===== //

// Create a new tree node
TreeNode* createNode() {
  TreeNode* node = new TreeNode();
  node->left = nullptr;
  node->right = nullptr;
  node->isLeaf = false;
  node->value = 0;
  node->featureIndex = -1;
  node->threshold = 0;
  return node;
}

// Calculate variance of labels
float calculateVariance(float labels[], int count) {
  if (count <= 1) return 0;
  
  float mean = 0;
  for (int i = 0; i < count; i++) {
    mean += labels[i];
  }
  mean /= count;
  
  float variance = 0;
  for (int i = 0; i < count; i++) {
    variance += pow(labels[i] - mean, 2);
  }
  return variance / count;
}

// Find best split for a node
void findBestSplit(TrainingSample samples[], int indices[], int count, 
                   int& bestFeature, float& bestThreshold, float& bestGain) {
  bestGain = 0;
  
  // Extract labels
  float labels[count];
  for (int i = 0; i < count; i++) {
    labels[i] = samples[indices[i]].label;
  }
  float parentVariance = calculateVariance(labels, count);
  
  // Try each feature
  for (int f = 0; f < NUM_FEATURES; f++) {
    // Get feature values
    float featureValues[count];
    for (int i = 0; i < count; i++) {
      featureValues[i] = samples[indices[i]].features[f];
    }
    
    // Sort indices by feature value
    int sortedIndices[count];
    for (int i = 0; i < count; i++) sortedIndices[i] = indices[i];
    
    for (int i = 0; i < count - 1; i++) {
      for (int j = i + 1; j < count; j++) {
        if (featureValues[j] < featureValues[i]) {
          int temp = sortedIndices[i];
          sortedIndices[i] = sortedIndices[j];
          sortedIndices[j] = temp;
          
          float tempVal = featureValues[i];
          featureValues[i] = featureValues[j];
          featureValues[j] = tempVal;
        }
      }
    }
    
    // Try different thresholds
    for (int t = 0; t < count - 1; t++) {
      float threshold = (featureValues[t] + featureValues[t + 1]) / 2;
      
      // Split data
      int leftCount = 0, rightCount = 0;
      float leftLabels[count], rightLabels[count];
      
      for (int i = 0; i < count; i++) {
        if (featureValues[i] <= threshold) {
          leftLabels[leftCount++] = samples[sortedIndices[i]].label;
        } else {
          rightLabels[rightCount++] = samples[sortedIndices[i]].label;
        }
      }
      
      if (leftCount == 0 || rightCount == 0) continue;
      
      float leftVariance = calculateVariance(leftLabels, leftCount);
      float rightVariance = calculateVariance(rightLabels, rightCount);
      float gain = parentVariance - (leftCount * leftVariance + rightCount * rightVariance) / count;
      
      if (gain > bestGain) {
        bestGain = gain;
        bestFeature = f;
        bestThreshold = threshold;
      }
    }
  }
}

// Build decision tree recursively
TreeNode* buildTree(TrainingSample samples[], int indices[], int count, int depth) {
  TreeNode* node = createNode();
  
  // Check stop conditions
  if (depth >= MAX_DEPTH || count < 5) {
    node->isLeaf = true;
    float sum = 0;
    for (int i = 0; i < count; i++) {
      sum += samples[indices[i]].label;
    }
    node->value = sum / count;
    return node;
  }
  
  // Check if all labels are same
  bool allSame = true;
  for (int i = 1; i < count; i++) {
    if (samples[indices[i]].label != samples[indices[0]].label) {
      allSame = false;
      break;
    }
  }
  
  if (allSame) {
    node->isLeaf = true;
    node->value = samples[indices[0]].label;
    return node;
  }
  
  // Find best split
  int bestFeature;
  float bestThreshold, bestGain;
  findBestSplit(samples, indices, count, bestFeature, bestThreshold, bestGain);
  
  if (bestGain < 0.01) {
    node->isLeaf = true;
    float sum = 0;
    for (int i = 0; i < count; i++) {
      sum += samples[indices[i]].label;
    }
    node->value = sum / count;
    return node;
  }
  
  node->featureIndex = bestFeature;
  node->threshold = bestThreshold;
  
  // Split data
  int leftIndices[count], rightIndices[count];
  int leftCount = 0, rightCount = 0;
  
  for (int i = 0; i < count; i++) {
    if (samples[indices[i]].features[bestFeature] <= bestThreshold) {
      leftIndices[leftCount++] = indices[i];
    } else {
      rightIndices[rightCount++] = indices[i];
    }
  }
  
  // Build children
  node->left = buildTree(samples, leftIndices, leftCount, depth + 1);
  node->right = buildTree(samples, rightIndices, rightCount, depth + 1);
  
  return node;
}

// Normalize features
void normalizeFeatures(float features[]) {
  for (int i = 0; i < NUM_FEATURES; i++) {
    features[i] = (features[i] - featureMeans[i]) / (featureStds[i] + 0.001);
  }
}

// Predict using a single tree
float predictTree(TreeNode* node, float features[]) {
  if (node->isLeaf) {
    return node->value;
  }
  
  if (features[node->featureIndex] <= node->threshold) {
    return predictTree(node->left, features);
  } else {
    return predictTree(node->right, features);
  }
}

// Predict using random forest
float randomForestPredict(float features[]) {
  float normalizedFeatures[NUM_FEATURES];
  for (int i = 0; i < NUM_FEATURES; i++) {
    normalizedFeatures[i] = features[i];
  }
  normalizeFeatures(normalizedFeatures);
  
  float sum = 0;
  for (int i = 0; i < NUM_TREES; i++) {
    sum += predictTree(forest[i].root, normalizedFeatures);
  }
  
  float prediction = sum / NUM_TREES;
  
  // Clamp between 0 and 100
  if (prediction < 0) prediction = 0;
  if (prediction > 100) prediction = 100;
  
  return prediction;
}

// Train random forest with current data
void trainRandomForest() {
  if (trainingDataCount < 20) {
    Serial.println("Not enough training data. Need at least 20 samples.");
    return;
  }
  
  Serial.println("Training Random Forest model...");
  
  // Bootstrap sampling and train trees
  for (int t = 0; t < NUM_TREES; t++) {
    // Bootstrap sample
    int sampleIndices[trainingDataCount];
    for (int i = 0; i < trainingDataCount; i++) {
      int idx = random(trainingDataCount);
      sampleIndices[i] = idx;
    }
    
    // Build tree
    forest[t].root = buildTree(trainingData, sampleIndices, trainingDataCount, 0);
  }
  
  Serial.println("Random Forest training complete!");
}

// Update feature statistics
void updateFeatureStats() {
  if (trainingDataCount == 0) return;
  
  // Calculate means
  for (int i = 0; i < NUM_FEATURES; i++) {
    featureMeans[i] = 0;
  }
  
  for (int i = 0; i < trainingDataCount; i++) {
    for (int f = 0; f < NUM_FEATURES; f++) {
      featureMeans[f] += trainingData[i].features[f];
    }
  }
  
  for (int f = 0; f < NUM_FEATURES; f++) {
    featureMeans[f] /= trainingDataCount;
  }
  
  // Calculate standard deviations
  for (int i = 0; i < NUM_FEATURES; i++) {
    featureStds[i] = 0;
  }
  
  for (int i = 0; i < trainingDataCount; i++) {
    for (int f = 0; f < NUM_FEATURES; f++) {
      featureStds[f] += pow(trainingData[i].features[f] - featureMeans[f], 2);
    }
  }
  
  for (int f = 0; f < NUM_FEATURES; f++) {
    featureStds[f] = sqrt(featureStds[f] / trainingDataCount);
    if (featureStds[f] < 0.001) featureStds[f] = 0.001;
  }
}

// Add training sample
void addTrainingSample(float temp, int flame, float hum, float risk) {
  if (trainingDataCount < 200) {
    trainingData[trainingDataCount].features[0] = temp;
    trainingData[trainingDataCount].features[1] = flame;
    trainingData[trainingDataCount].features[2] = hum;
    trainingData[trainingDataCount].features[3] = previousRiskScore;
    trainingData[trainingDataCount].label = risk;
    trainingDataCount++;
  } else {
    // Shift older data
    for (int i = 0; i < 199; i++) {
      trainingData[i] = trainingData[i + 1];
    }
    trainingData[199].features[0] = temp;
    trainingData[199].features[1] = flame;
    trainingData[199].features[2] = hum;
    trainingData[199].features[3] = previousRiskScore;
    trainingData[199].label = risk;
  }
}

// Calculate fire risk using Random Forest
float calculateFireRiskRF(float temp, int flame, float hum, float prevRisk) {
  float features[NUM_FEATURES] = {temp, (float)flame, hum, prevRisk};
  float prediction = randomForestPredict(features);
  
  // Apply domain-specific rules for better accuracy
  // Extreme conditions override prediction
  if (temp > 60 || flame < 500) {
    prediction = 95 + (temp - 60) / 2;
    if (prediction > 100) prediction = 100;
  } else if (temp > 50 || flame < 1000) {
    if (prediction < 80) prediction = 80;
  } else if (temp > 40) {
    if (prediction < 50) prediction = 50;
  }
  
  // Low humidity increases risk
  if (hum < 30 && prediction < 70) {
    prediction += 10;
  }
  
  return prediction;
}

// Update Random Forest model periodically
void updateRandomForestModel() {
  if (millis() - lastModelUpdate > MODEL_UPDATE_INTERVAL && trainingDataCount >= 20) {
    updateFeatureStats();
    trainRandomForest();
    lastModelUpdate = millis();
  }
}

// ===== SETUP FUNCTION ===== //
void setup() {
  Serial.begin(115200);
  Serial.println("\n\n=== 🔥 IGNISAID - FIRE & RESCUE ROVER 🔥 ===");
  Serial.println("=== Random Forest Fire Prediction Model ===");
  startTime = millis();
  
  // Initialize Random Forest with default training data
  Serial.println("Initializing Random Forest model...");
  randomSeed(analogRead(34));
  
  // Add synthetic training data for initial model
  addTrainingSample(25, 3500, 50, 10);
  addTrainingSample(30, 3000, 45, 20);
  addTrainingSample(35, 2500, 40, 30);
  addTrainingSample(40, 2000, 35, 45);
  addTrainingSample(45, 1500, 30, 60);
  addTrainingSample(50, 1000, 25, 75);
  addTrainingSample(55, 500, 20, 90);
  addTrainingSample(60, 200, 15, 98);
  addTrainingSample(28, 3200, 48, 15);
  addTrainingSample(33, 2800, 42, 25);
  addTrainingSample(38, 2300, 38, 40);
  addTrainingSample(43, 1800, 33, 55);
  addTrainingSample(48, 1200, 28, 70);
  addTrainingSample(53, 800, 23, 85);
  addTrainingSample(58, 300, 18, 95);
  
  updateFeatureStats();
  trainRandomForest();
  
  // Initialize Temperature Sensor
  sensors.begin();
  Serial.println("✓ DS18B20 Temperature Sensor initialized");
  
  // Initialize Flame Sensor
  pinMode(FLAME_SENSOR, INPUT);
  Serial.println("✓ Flame Sensor initialized");
  
  // Initialize GPS
  gpsSerial.begin(9600, SERIAL_8N1, GPS_RX_PIN, GPS_TX_PIN);
  Serial.println("✓ GPS Serial initialized");
  
  // Motor Setup
  pinMode(ENA, OUTPUT);
  pinMode(IN1, OUTPUT);
  pinMode(IN2, OUTPUT);
  pinMode(IN3, OUTPUT);
  pinMode(IN4, OUTPUT);
  pinMode(ENB, OUTPUT);
  stopMotors();
  Serial.println("✓ Motor pins initialized");
  
  // Ultrasonic Sensor Setup
  pinMode(TRIG_PIN, OUTPUT);
  pinMode(ECHO_PIN, INPUT);
  Serial.println("✓ Ultrasonic sensor initialized");
  
  // Servo Motor Setup
  ESP32PWM::allocateTimer(0);
  ESP32PWM::allocateTimer(1);
  ESP32PWM::allocateTimer(2);
  ESP32PWM::allocateTimer(3);
  obstacleServo.setPeriodHertz(50);
  obstacleServo.attach(SERVO_PIN, 500, 2400);
  obstacleServo.write(90);
  delay(500);
  Serial.println("✓ Servo initialized");
  
  // Initialize radar points
  for (int i = 0; i < NUM_RADAR_POINTS; i++) {
    radarPoints[i].angle = i * 20;
    radarPoints[i].distance = 0;
    radarPoints[i].detected = false;
  }
  
  // Connect to WiFi
  WiFi.begin(ssid, password);
  Serial.print("Connecting to WiFi");
  int wifiAttempts = 0;
  while (WiFi.status() != WL_CONNECTED && wifiAttempts < 30) {
    delay(500);
    Serial.print(".");
    wifiAttempts++;
  }
  
  if (WiFi.status() == WL_CONNECTED) {
    Serial.println("\n✓ WiFi Connected!");
    ipAddress = WiFi.localIP().toString();
    Serial.println("IP Address: " + ipAddress);
  } else {
    Serial.println("\n✗ WiFi Connection Failed!");
    Serial.println("Starting in AP mode...");
    WiFi.softAP("IGNISAID_Rover", "fire12345");
    ipAddress = WiFi.softAPIP().toString();
    Serial.println("AP IP Address: " + ipAddress);
  }
  
  // Web Server Routes
  server.on("/", handleHome);
  server.on("/data", handleData);
  server.on("/set-destination", handleSetDestination);
  server.on("/stop", handleStop);
  server.on("/mode", handleMode);
  server.on("/manual", handleManualControl);
  server.on("/download", handleDownloadData);
  server.on("/clear", handleClearData);
  server.on("/history", handleGetHistory);
  
  server.begin();
  Serial.println("✓ HTTP server started");
  Serial.println("=== SYSTEM READY ===\n");
  Serial.print("Access the web interface at: http://");
  Serial.println(ipAddress);
}

// ===== MAIN LOOP ===== //
void loop() {
  // Read GPS data continuously
  while (gpsSerial.available() > 0) {
    char c = gpsSerial.read();
    if (gps.encode(c)) {
      updateGPS();
    }
  }
  
  // Read sensors at regular intervals
  static unsigned long lastSensorRead = 0;
  if (millis() - lastSensorRead > 500) {
    readSensors();
    lastSensorRead = millis();
  }
  
  // Check fire conditions and generate alerts
  checkFireConditions();
  
  // Update Random Forest model periodically
  updateRandomForestModel();
  
  // Log data periodically (every 2 seconds)
  if (millis() - lastLogTime > LOG_INTERVAL) {
    logDataToMemory();
    addToHistory();
    lastLogTime = millis();
  }
  
  // Print GPS status every 30 seconds
  if (millis() - lastGPSUpdate > 30000) {
    printGPSInfo();
    lastGPSUpdate = millis();
  }
  
  // Update radar scan
  updateRadar();
  
  // Check for obstacles
  obstacleDistance = getDistance();
  obstacleAvoidance();
  
  // Mode-based operation
  if (currentMode == AUTO) {
    if (hasDestination && !destinationReached && !obstacleDetected && gpsValid) {
      navigateToDestination();
    }
  } else if (currentMode == MANUAL) {
    manualControl();
  }
  
  server.handleClient();
  delay(10);
}

// ===== SENSOR READING ===== //
void readSensors() {
  // Read temperature
  sensors.requestTemperatures();
  temperatureC = sensors.getTempCByIndex(0);
  if (temperatureC == DEVICE_DISCONNECTED_C || temperatureC > 100 || temperatureC < -10) {
    temperatureC = 25.0;
  }
  
  // Read flame sensor (lower value = more flame)
  flameValue = analogRead(FLAME_SENSOR);
  
  // Simulate humidity with temperature correlation
  humidity = 45.0 + (sin(millis() / 10000.0) * 5) - (temperatureC - 25) * 0.5;
  if (humidity < 10) humidity = 10;
  if (humidity > 90) humidity = 90;
  
  // Determine fire detection
  fireDetected = (flameValue < 2500 || temperatureC > 50);
}

// ===== CHECK FIRE CONDITIONS USING RANDOM FOREST ===== //
void checkFireConditions() {
  // Calculate fire risk using Random Forest
  float newRiskScore = calculateFireRiskRF(temperatureC, flameValue, humidity, previousRiskScore);
  
  // Smooth the risk score (moving average)
  fireRiskScore = fireRiskScore * 0.7 + newRiskScore * 0.3;
  
  // Add to training data
  addTrainingSample(temperatureC, flameValue, humidity, fireRiskScore);
  previousRiskScore = fireRiskScore;
  
  // Determine risk level
  if (fireRiskScore >= 85) fireRiskLevel = "CRITICAL";
  else if (fireRiskScore >= 70) fireRiskLevel = "HIGH";
  else if (fireRiskScore >= 45) fireRiskLevel = "MEDIUM";
  else if (fireRiskScore >= 20) fireRiskLevel = "LOW";
  else fireRiskLevel = "MINIMAL";
  
  // Determine fire intensity
  if (flameValue < 500 || temperatureC > 65) {
    fireIntensity = "CRITICAL";
  } else if (flameValue < 1000 || temperatureC > 55) {
    fireIntensity = "HIGH";
  } else if (flameValue < 1800 || temperatureC > 45) {
    fireIntensity = "MEDIUM";
  } else if (flameValue < 2500 || temperatureC > 35) {
    fireIntensity = "LOW";
  } else {
    fireIntensity = "NONE";
  }
  
  // Temperature based alerts
  if (temperatureC > 60) {
    sendAlert("CRITICAL", "🔥 Extreme temperature: " + String(temperatureC) + "°C (Risk: " + String(fireRiskScore, 0) + "%)");
  } else if (temperatureC > 50) {
    sendAlert("HIGH", "🔥 High temperature: " + String(temperatureC) + "°C (Risk: " + String(fireRiskScore, 0) + "%)");
  } else if (temperatureC > 40) {
    sendAlert("WARNING", "⚠️ Elevated temperature: " + String(temperatureC) + "°C");
  }
  
  // Flame based alerts
  if (flameValue < 500) {
    sendAlert("CRITICAL", "🔥 DIRECT FLAME DETECTED! Risk: " + String(fireRiskScore, 0) + "%");
  } else if (flameValue < 1000) {
    sendAlert("HIGH", "🔥 Intense fire detected (Risk: " + String(fireRiskScore, 0) + "%)");
  } else if (flameValue < 1500) {
    sendAlert("WARNING", "⚠️ Fire detected (Risk: " + String(fireRiskScore, 0) + "%)");
  }
  
  // Obstacle alerts
  if (obstacleDistance > 0 && obstacleDistance < 20) {
    sendAlert("WARNING", "⚠️ Obstacle very close: " + String(obstacleDistance) + "cm");
  }
}

// ===== GET FIRE STATUS STRING ===== //
String getFireStatus() {
  if (fireRiskScore >= 85) return "🔥 CRITICAL FIRE!";
  if (fireRiskScore >= 70) return "🔥 HIGH FIRE";
  if (fireRiskScore >= 45) return "⚠️ MEDIUM FIRE";
  if (fireRiskScore >= 20) return "⚡ LOW FIRE";
  if (temperatureC > 50) return "🔥 HIGH TEMP";
  if (temperatureC > 40) return "⚠️ WARM";
  return "✅ SAFE";
}

// ===== GET TEMPERATURE COLOR ===== //
String getTemperatureColor(float temp) {
  if (temp > 60) return "#FF0000";
  if (temp > 50) return "#FF4500";
  if (temp > 40) return "#FFA500";
  if (temp > 30) return "#FFFF00";
  if (temp > 20) return "#87CEEB";
  return "#0000FF";
}

// ===== SEND ALERT ===== //
void sendAlert(String type, String message) {
  if (millis() - lastAlertTime < ALERT_COOLDOWN) {
    return;
  }
  
  Alert newAlert;
  newAlert.type = type;
  newAlert.message = message;
  newAlert.timestamp = millis();
  newAlert.temperature = temperatureC;
  newAlert.flameValue = flameValue;
  newAlert.lat = currentLat;
  newAlert.lng = currentLng;
  newAlert.riskScore = fireRiskScore;
  newAlert.time = gpsTime;
  
  alerts[alertCount % MAX_ALERTS] = newAlert;
  alertCount++;
  
  lastAlertTime = millis();
  
  Serial.println("ALERT [" + type + "]: " + message + " (Risk: " + String(fireRiskScore, 0) + "%)");
}

// ===== LOG DATA TO MEMORY ===== //
void logDataToMemory() {
  LogEntry entry;
  entry.timestamp = millis();
  entry.temperature = temperatureC;
  entry.flameValue = flameValue;
  entry.distance = obstacleDistance;
  entry.lat = currentLat;
  entry.lng = currentLng;
  entry.speed = currentSpeed;
  entry.satellites = currentSatellites;
  entry.fireRisk = fireRiskLevel;
  entry.humidity = humidity;
  entry.riskScore = fireRiskScore;
  entry.time = gpsTime;
  entry.date = gpsDate;
  
  logBuffer[logIndex % MAX_LOG_ENTRIES] = entry;
  logIndex++;
}

// ===== ADD TO HISTORY ===== //
void addToHistory() {
  HistoryPoint point;
  point.timestamp = millis();
  point.temperature = temperatureC;
  point.flameValue = flameValue;
  point.distance = obstacleDistance;
  point.riskScore = fireRiskScore;
  
  historyBuffer[historyIndex % MAX_HISTORY_POINTS] = point;
  historyIndex++;
}

// ===== GENERATE CSV ===== //
String generateCSVData() {
  String csv = "Timestamp,Temperature(°C),Flame Value,Distance(cm),Latitude,Longitude,Speed(km/h),Satellites,Fire Risk,Risk Score(%),Humidity(%),Time,Date\n";
  
  int start = 0;
  int end = logIndex;
  if (logIndex > MAX_LOG_ENTRIES) {
    start = logIndex - MAX_LOG_ENTRIES;
  }
  
  for (int i = start; i < end; i++) {
    int idx = i % MAX_LOG_ENTRIES;
    csv += String(logBuffer[idx].timestamp) + ",";
    csv += String(logBuffer[idx].temperature) + ",";
    csv += String(logBuffer[idx].flameValue) + ",";
    csv += String(logBuffer[idx].distance) + ",";
    csv += String(logBuffer[idx].lat, 6) + ",";
    csv += String(logBuffer[idx].lng, 6) + ",";
    csv += String(logBuffer[idx].speed) + ",";
    csv += String(logBuffer[idx].satellites) + ",";
    csv += logBuffer[idx].fireRisk + ",";
    csv += String(logBuffer[idx].riskScore) + ",";
    csv += String(logBuffer[idx].humidity) + ",";
    csv += logBuffer[idx].time + ",";
    csv += logBuffer[idx].date + "\n";
  }
  
  return csv;
}

// ===== GPS FUNCTIONS ===== //
void updateGPS() {
  if (gps.location.isValid()) {
    currentLat = gps.location.lat();
    currentLng = gps.location.lng();
    gpsValid = true;
  }
  
  if (gps.speed.isValid()) {
    currentSpeed = gps.speed.kmph();
  }
  
  if (gps.course.isValid()) {
    currentCourse = gps.course.deg();
    currentDirection = TinyGPSPlus::cardinal(currentCourse);
  }
  
  if (gps.satellites.isValid()) {
    currentSatellites = gps.satellites.value();
  }
  
  if (gps.altitude.isValid()) {
    currentAltitude = gps.altitude.meters();
  }
  
  if (gps.hdop.isValid()) {
    currentHDOP = gps.hdop.hdop();
  }
  
  if (gps.time.isValid()) {
    char timeStr[20];
    sprintf(timeStr, "%02d:%02d:%02d", 
            gps.time.hour(), 
            gps.time.minute(), 
            gps.time.second());
    gpsTime = String(timeStr);
  }
  
  if (gps.date.isValid()) {
    char dateStr[20];
    sprintf(dateStr, "%02d/%02d/%02d", 
            gps.date.day(), 
            gps.date.month(), 
            gps.date.year());
    gpsDate = String(dateStr);
  }
}

void printGPSInfo() {
  Serial.println("\n=== IGNISAID Status (Random Forest) ===");
  Serial.println("Fire Risk: " + fireRiskLevel + " (Score: " + String(fireRiskScore, 1) + "%)");
  Serial.println("Temperature: " + String(temperatureC) + "°C");
  Serial.println("Flame Value: " + String(flameValue));
  Serial.println("Humidity: " + String(humidity, 1) + "%");
  Serial.println("GPS: " + String(currentSatellites) + " sats, " + (gpsValid ? "FIXED" : "NO FIX"));
  Serial.println("Training Samples: " + String(trainingDataCount));
  if (gpsValid) {
    Serial.print("Position: "); Serial.print(currentLat, 6); Serial.print(", "); Serial.println(currentLng, 6);
  }
  Serial.println("========================\n");
}

// ===== RADAR SCANNING ===== //
void updateRadar() {
  if (millis() - lastScanTime > SCAN_DELAY) {
    lastScanTime = millis();
    
    if (scanningDirection) {
      currentScanAngle += 2;
      if (currentScanAngle >= 180) {
        currentScanAngle = 180;
        scanningDirection = false;
      }
    } else {
      currentScanAngle -= 2;
      if (currentScanAngle <= 0) {
        currentScanAngle = 0;
        scanningDirection = true;
      }
    }
    
    obstacleServo.write(currentScanAngle);
    
    int distance = getDistance();
    int radarIndex = map(currentScanAngle, 0, 180, 0, NUM_RADAR_POINTS - 1);
    radarPoints[radarIndex].angle = currentScanAngle;
    radarPoints[radarIndex].distance = distance;
    radarPoints[radarIndex].detected = (distance > 0 && distance < 200);
  }
}

// ===== OBSTACLE AVOIDANCE ===== //
void obstacleAvoidance() {
  if (obstacleDistance > 0 && obstacleDistance < OBSTACLE_DISTANCE) {
    if (!obstacleDetected) {
      obstacleDetected = true;
      stopMotors();
      scanArea();
      avoidObstacle();
    }
  } else {
    obstacleDetected = false;
  }
}

int getDistance() {
  digitalWrite(TRIG_PIN, LOW);
  delayMicroseconds(2);
  digitalWrite(TRIG_PIN, HIGH);
  delayMicroseconds(10);
  digitalWrite(TRIG_PIN, LOW);
  
  long duration = pulseIn(ECHO_PIN, HIGH, 30000);
  if (duration == 0) return 400;
  int distance = duration * 0.034 / 2;
  return distance;
}

void scanArea() {
  Serial.println("Scanning area for clear path...");
  
  int distances[5];
  int angles[] = {0, 45, 90, 135, 180};
  
  for (int i = 0; i < 5; i++) {
    obstacleServo.write(angles[i]);
    delay(300);
    distances[i] = getDistance();
    Serial.println("Angle " + String(angles[i]) + ": " + String(distances[i]) + "cm");
  }
  
  obstacleServo.write(90);
  delay(300);
}

void avoidObstacle() {
  Serial.println("Avoiding obstacle...");
  
  obstacleServo.write(0);
  delay(300);
  int leftDistance = getDistance();
  
  obstacleServo.write(180);
  delay(300);
  int rightDistance = getDistance();
  
  obstacleServo.write(90);
  delay(300);
  
  if (leftDistance > rightDistance && leftDistance > CLEAR_DISTANCE) {
    Serial.println("Turning left to avoid obstacle");
    turnLeft();
    delay(800);
    stopMotors();
    delay(200);
    moveForward();
    delay(1000);
    stopMotors();
    turnRight();
    delay(800);
    stopMotors();
  } else if (rightDistance > CLEAR_DISTANCE) {
    Serial.println("Turning right to avoid obstacle");
    turnRight();
    delay(800);
    stopMotors();
    delay(200);
    moveForward();
    delay(1000);
    stopMotors();
    turnLeft();
    delay(800);
    stopMotors();
  } else {
    Serial.println("No clear path, backing up");
    moveBackward();
    delay(1000);
    stopMotors();
    turnRight();
    delay(1600);
    stopMotors();
  }
  
  obstacleDetected = false;
  Serial.println("Obstacle avoidance completed");
}

// ===== MOTOR CONTROL ===== //
void moveForward() {
  digitalWrite(IN1, HIGH);
  digitalWrite(IN2, LOW);
  digitalWrite(IN3, HIGH);
  digitalWrite(IN4, LOW);
  analogWrite(ENA, 200);
  analogWrite(ENB, 200);
}

void moveBackward() {
  digitalWrite(IN1, LOW);
  digitalWrite(IN2, HIGH);
  digitalWrite(IN3, LOW);
  digitalWrite(IN4, HIGH);
  analogWrite(ENA, 150);
  analogWrite(ENB, 150);
}

void turnRight() {
  digitalWrite(IN1, HIGH);
  digitalWrite(IN2, LOW);
  digitalWrite(IN3, LOW);
  digitalWrite(IN4, HIGH);
  analogWrite(ENA, 150);
  analogWrite(ENB, 150);
}

void turnLeft() {
  digitalWrite(IN1, LOW);
  digitalWrite(IN2, HIGH);
  digitalWrite(IN3, HIGH);
  digitalWrite(IN4, LOW);
  analogWrite(ENA, 150);
  analogWrite(ENB, 150);
}

void stopMotors() {
  digitalWrite(IN1, LOW);
  digitalWrite(IN2, LOW);
  digitalWrite(IN3, LOW);
  digitalWrite(IN4, LOW);
  analogWrite(ENA, 0);
  analogWrite(ENB, 0);
}

// ===== MANUAL CONTROL ===== //
void manualControl() {
  if (manualForward) {
    moveForward();
  } else if (manualBackward) {
    moveBackward();
  } else if (manualLeft) {
    turnLeft();
  } else if (manualRight) {
    turnRight();
  } else {
    stopMotors();
  }
}

// ===== NAVIGATION ===== //
void navigateToDestination() {
  if (!gpsValid) {
    Serial.println("Waiting for GPS fix...");
    stopMotors();
    return;
  }
  
  float targetCourse = TinyGPSPlus::courseTo(currentLat, currentLng, targetLat, targetLng);
  float angleDiff = normalizeAngle(targetCourse - currentCourse);
  
  float distanceToDest = TinyGPSPlus::distanceBetween(currentLat, currentLng, targetLat, targetLng);
  
  if (distanceToDest < 5.0) {
    destinationReached = true;
    stopMotors();
    sendAlert("INFO", "✓ Destination reached!");
    Serial.println("✓ DESTINATION REACHED!");
    return;
  }
  
  if (angleDiff > 15 && angleDiff < 180) {
    turnRight();
  } else if (angleDiff < 345 && angleDiff > 180) {
    turnLeft();
  } else {
    moveForward();
  }
}

float normalizeAngle(float angle) {
  while (angle < 0) angle += 360;
  while (angle >= 360) angle -= 360;
  return angle;
}

// ===== WEB SERVER HANDLERS ===== //
void handleHome() {
  String html = R"rawliteral(
<!DOCTYPE html>
<html>
<head>
  <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
  <title>IGNISAID - AI Fire Rescue Rover</title>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.7.1/dist/leaflet.css" />
  <link href="https://fonts.googleapis.com/css2?family=Orbitron:wght@400;500;700;900&family=Rajdhani:wght@300;400;500;600;700&display=swap" rel="stylesheet">
  <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css">
  <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
  <style>
    :root {
      --primary: #ff3b3b;
      --secondary: #ff8c00;
      --danger: #ff0000;
      --warning: #ffaa00;
      --success: #00cc66;
      --info: #00aaff;
      --ai: #9b59b6;
      --dark: #0a0a0a;
      --darker: #000000;
      --light: #f0f0f0;
      --fire-red: #ff4444;
      --fire-orange: #ff8844;
      --fire-yellow: #ffcc44;
      --neon-blue: #00ffff;
      --neon-green: #00ffaa;
    }
    
    * { box-sizing: border-box; margin: 0; padding: 0; }
    
    body {
      font-family: 'Rajdhani', sans-serif;
      background: linear-gradient(135deg, #1a1a1a, #2a2a2a);
      color: var(--light);
      line-height: 1.6;
    }
    
    .container {
      max-width: 1600px;
      margin: 0 auto;
      padding: 15px;
    }
    
    header {
      background: linear-gradient(135deg, #ff3b3b, #8b0000);
      color: white;
      padding: 15px 0;
      text-align: center;
      box-shadow: 0 4px 20px rgba(255,0,0,0.3);
      margin-bottom: 20px;
      border-bottom: 3px solid var(--fire-orange);
      position: relative;
      overflow: hidden;
    }
    
    header::before {
      content: "🤖";
      position: absolute;
      left: 10px;
      top: 50%;
      transform: translateY(-50%);
      font-size: 2.5rem;
      opacity: 0.3;
    }
    
    header::after {
      content: "🔥";
      position: absolute;
      right: 10px;
      top: 50%;
      transform: translateY(-50%);
      font-size: 2.5rem;
      opacity: 0.3;
      animation: flameFlicker 0.5s infinite;
    }
    
    @keyframes flameFlicker {
      0%, 100% { opacity: 0.3; transform: translateY(-50%) scale(1); }
      50% { opacity: 0.6; transform: translateY(-50%) scale(1.1); }
    }
    
    h1 { 
      font-family: 'Orbitron', sans-serif;
      font-weight: 900;
      font-size: 2rem;
      margin-bottom: 5px;
      text-shadow: 0 0 20px rgba(255,255,255,0.5);
      letter-spacing: 2px;
    }
    
    .ai-badge {
      background: linear-gradient(135deg, #9b59b6, #6c3483);
      padding: 5px 15px;
      border-radius: 20px;
      display: inline-block;
      font-size: 0.8rem;
      margin-left: 10px;
      font-weight: bold;
    }
    
    .ip-address {
      background-color: rgba(255,255,255,0.2);
      padding: 5px 15px;
      border-radius: 20px;
      display: inline-block;
      font-size: 0.8rem;
      margin-bottom: 5px;
      border: 1px solid rgba(255,255,255,0.3);
    }
    
    .fire-risk-badge {
      padding: 8px 20px;
      border-radius: 30px;
      display: inline-block;
      font-weight: 700;
      margin-left: 10px;
      font-size: 1rem;
      text-transform: uppercase;
      letter-spacing: 1px;
    }
    
    .risk-critical { background: var(--danger); color: white; animation: pulse 0.5s infinite; }
    .risk-high { background: var(--warning); color: black; animation: pulse 1s infinite; }
    .risk-medium { background: var(--secondary); color: black; }
    .risk-low { background: var(--success); color: black; }
    .risk-minimal { background: var(--info); color: black; }
    
    @keyframes pulse {
      0%, 100% { opacity: 1; }
      50% { opacity: 0.7; }
    }
    
    .map-controls {
      display: flex;
      gap: 8px;
      margin: 15px 0;
      flex-wrap: wrap;
      justify-content: center;
    }
    
    .map-btn {
      padding: 8px 15px;
      border: none;
      border-radius: 5px;
      cursor: pointer;
      font-weight: 600;
      transition: all 0.3s;
      background: #333;
      color: white;
      font-size: 0.9rem;
    }
    
    .map-btn.active {
      background: var(--primary);
      box-shadow: 0 0 15px var(--primary);
    }
    
    .dashboard {
      display: grid;
      grid-template-columns: 2fr 1fr;
      gap: 15px;
    }
    
    @media (max-width: 1000px) {
      .dashboard { grid-template-columns: 1fr; }
    }
    
    .panel {
      background: rgba(30,30,30,0.95);
      backdrop-filter: blur(10px);
      border-radius: 15px;
      border: 1px solid rgba(255,68,68,0.3);
      box-shadow: 0 10px 30px rgba(255,0,0,0.2);
      padding: 15px;
      transition: all 0.3s ease;
    }
    
    .panel:hover { 
      border-color: var(--fire-red);
      box-shadow: 0 10px 40px rgba(255,68,68,0.4);
    }
    
    .panel-title {
      font-family: 'Orbitron', sans-serif;
      font-size: 1.2rem;
      margin-bottom: 10px;
      color: var(--fire-red);
      display: flex;
      align-items: center;
      gap: 8px;
      text-transform: uppercase;
      letter-spacing: 1px;
      border-bottom: 2px solid rgba(255,68,68,0.3);
      padding-bottom: 8px;
    }
    
    #map { 
      height: 400px; 
      width: 100%; 
      border-radius: 12px; 
      overflow: hidden;
      border: 2px solid var(--fire-red);
    }
    
    .radar-container {
      position: relative;
      width: 100%;
      height: 250px;
      background: #000;
      border-radius: 12px;
      overflow: hidden;
      margin: 15px 0;
      border: 2px solid var(--neon-green);
    }
    
    #radarCanvas {
      width: 100%;
      height: 100%;
      background: #000;
    }
    
    .sensor-grid {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 10px;
      margin-top: 15px;
    }
    
    .sensor-card {
      background: linear-gradient(135deg, #2a2a2a, #1a1a1a);
      padding: 15px;
      border-radius: 10px;
      text-align: center;
      border: 1px solid;
    }
    
    .sensor-card.temp { border-color: var(--fire-orange); }
    .sensor-card.flame { border-color: var(--fire-red); }
    .sensor-card.distance { border-color: var(--neon-blue); }
    .sensor-card.humidity { border-color: var(--info); }
    
    .sensor-label {
      font-size: 0.8rem;
      color: #aaa;
      margin-bottom: 5px;
    }
    
    .sensor-value {
      font-size: 1.8rem;
      font-weight: 700;
      font-family: 'Orbitron', sans-serif;
    }
    
    .sensor-unit {
      font-size: 0.8rem;
      color: #888;
    }
    
    .temp-critical { color: var(--fire-red); text-shadow: 0 0 20px var(--fire-red); animation: tempPulse 1s infinite; }
    .temp-high { color: var(--fire-orange); }
    .temp-warm { color: var(--fire-yellow); }
    .temp-cool { color: var(--neon-blue); }
    .temp-cold { color: var(--neon-green); }
    
    @keyframes tempPulse {
      0%, 100% { text-shadow: 0 0 10px red; }
      50% { text-shadow: 0 0 30px red; }
    }
    
    .flame-critical { 
      color: var(--fire-red); 
      animation: flameAlert 0.3s infinite;
      font-weight: 900;
    }
    
    @keyframes flameAlert {
      0%, 100% { color: var(--fire-red); text-shadow: 0 0 20px red; }
      50% { color: white; text-shadow: 0 0 40px orange; }
    }
    
    .mode-selector {
      display: flex;
      gap: 8px;
      margin: 15px 0;
    }
    
    .mode-btn {
      flex: 1;
      padding: 12px;
      border: none;
      border-radius: 8px;
      cursor: pointer;
      font-weight: 700;
      font-size: 1rem;
      transition: all 0.3s;
      background: #333;
      color: white;
      font-family: 'Orbitron', sans-serif;
      text-transform: uppercase;
      letter-spacing: 1px;
    }
    
    .mode-btn.active { 
      transform: scale(1.02); 
      box-shadow: 0 0 20px;
    }
    
    .mode-auto.active { background: var(--primary); box-shadow: 0 0 20px var(--primary); }
    .mode-manual.active { background: var(--info); box-shadow: 0 0 20px var(--info); }
    
    .manual-controls {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 10px;
      margin-top: 15px;
    }
    
    .control-btn {
      aspect-ratio: 1;
      border: none;
      border-radius: 12px;
      background: linear-gradient(135deg, #3a3a3a, #2a2a2a);
      cursor: pointer;
      font-size: 2rem;
      transition: all 0.2s;
      color: white;
      border: 1px solid #555;
    }
    
    .control-btn:active { 
      transform: scale(0.95); 
      background: var(--primary);
      box-shadow: 0 0 30px var(--primary);
    }
    .control-btn.active { 
      background: var(--primary); 
      box-shadow: 0 0 30px var(--primary);
    }
    
    .alert-panel {
      background: rgba(255,0,0,0.15);
      border: 2px solid var(--danger);
      border-radius: 10px;
      padding: 10px;
      margin: 15px 0;
      max-height: 150px;
      overflow-y: auto;
    }
    
    .alert-item {
      padding: 6px;
      border-bottom: 1px solid rgba(255,255,255,0.1);
      font-size: 0.85rem;
      display: flex;
      align-items: center;
      gap: 8px;
    }
    
    .alert-critical { color: var(--danger); font-weight: 700; }
    .alert-high { color: var(--warning); font-weight: 600; }
    .alert-warning { color: var(--secondary); }
    
    .data-controls {
      display: flex;
      gap: 10px;
      margin: 15px 0;
      flex-wrap: wrap;
    }
    
    .data-btn {
      padding: 10px 20px;
      border: none;
      border-radius: 8px;
      cursor: pointer;
      font-weight: 600;
      transition: all 0.3s;
      font-size: 0.9rem;
      display: flex;
      align-items: center;
      gap: 8px;
    }
    
    .download-btn { background: var(--success); color: black; }
    .clear-btn { background: var(--danger); color: white; }
    
    .chart-container {
      height: 250px;
      margin: 15px 0;
      background: rgba(0,0,0,0.5);
      border-radius: 10px;
      padding: 10px;
    }
    
    .stats-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
      gap: 10px;
      margin: 15px 0;
    }
    
    .stat-card {
      background: linear-gradient(135deg, #2a2a2a, #1f1f1f);
      padding: 12px;
      border-radius: 8px;
      text-align: center;
    }
    
    .stat-label { font-size: 0.8rem; color: #aaa; margin-bottom: 3px; }
    .stat-value { font-size: 1.5rem; font-weight: 700; }
    
    .ai-stats {
      background: linear-gradient(135deg, #9b59b6, #6c3483);
      padding: 10px;
      border-radius: 8px;
      margin-top: 10px;
      text-align: center;
    }
    
    .ai-stats span {
      font-size: 0.8rem;
    }
    
    .heat-legend {
      display: flex;
      gap: 8px;
      margin: 10px 0;
      flex-wrap: wrap;
      justify-content: center;
    }
    
    .legend-item {
      display: flex;
      align-items: center;
      gap: 5px;
      font-size: 0.75rem;
    }
    
    .legend-color {
      width: 16px;
      height: 16px;
      border-radius: 4px;
    }
    
    .audio-alert {
      position: fixed;
      bottom: 20px;
      right: 20px;
      background: var(--danger);
      color: white;
      padding: 15px;
      border-radius: 50px;
      display: none;
      align-items: center;
      gap: 10px;
      animation: slideIn 0.3s;
      z-index: 1000;
      box-shadow: 0 0 30px red;
    }
    
    @keyframes slideIn {
      from { transform: translateX(100%); }
      to { transform: translateX(0); }
    }
    
    .destination-info {
      background: linear-gradient(135deg, var(--primary), var(--secondary));
      color: white;
      padding: 10px;
      border-radius: 8px;
      margin: 10px 0;
      text-align: center;
      font-weight: 600;
    }
    
    .footer {
      text-align: center;
      margin-top: 20px;
      padding: 15px;
      font-size: 0.8rem;
      color: #666;
    }
  </style>
</head>
<body>
  <header>
    <div class="container">
      <h1><i class="fas fa-fire-extinguisher"></i> IGNISAID <span class="ai-badge"><i class="fas fa-brain"></i> AI-Powered</span></h1>
      <div><span class="ip-address"><i class="fas fa-wifi"></i> IP: )rawliteral" + ipAddress + R"rawliteral(</span></div>
      <div><span class="fire-risk-badge" id="fireRisk">INITIALIZING...</span></div>
    </div>
  </header>
  
  <div class="container">
    <div class="map-controls">
      <button class="map-btn active" onclick="setMapLayer('street')"><i class="fas fa-map"></i> Street</button>
      <button class="map-btn" onclick="setMapLayer('satellite')"><i class="fas fa-satellite"></i> Satellite</button>
      <button class="map-btn" onclick="setMapLayer('terrain')"><i class="fas fa-mountain"></i> Terrain</button>
      <button class="map-btn" onclick="setMapLayer('wildfire')"><i class="fas fa-fire"></i> Wildfire</button>
    </div>
    
    <div class="mode-selector">
      <button class="mode-btn mode-auto" onclick="setMode('auto')" id="autoBtn">AUTO</button>
      <button class="mode-btn mode-manual active" onclick="setMode('manual')" id="manualBtn">MANUAL</button>
    </div>
    
    <div class="dashboard">
      <div class="panel">
        <h2 class="panel-title"><i class="fas fa-map-marked-alt"></i> Fire Surveillance Map</h2>
        <div id="map"></div>
        
        <div class="heat-legend">
          <div class="legend-item"><span class="legend-color" style="background: #0000FF;"></span> <20°C</div>
          <div class="legend-item"><span class="legend-color" style="background: #87CEEB;"></span> 20-30°C</div>
          <div class="legend-item"><span class="legend-color" style="background: #FFFF00;"></span> 30-40°C</div>
          <div class="legend-item"><span class="legend-color" style="background: #FFA500;"></span> 40-50°C</div>
          <div class="legend-item"><span class="legend-color" style="background: #FF4500;"></span> 50-60°C</div>
          <div class="legend-item"><span class="legend-color" style="background: #FF0000;"></span> >60°C</div>
        </div>
        
        <div style="display: flex; gap: 10px; margin-top: 15px;">
          <button id="setDestBtn" style="flex: 1; background: var(--primary); color: white; padding: 12px; border: none; border-radius: 8px; cursor: pointer;">
            <i class="fas fa-map-marker-alt"></i> Set Destination
          </button>
          <button id="stopBtn" style="flex: 1; background: var(--danger); color: white; padding: 12px; border: none; border-radius: 8px; cursor: pointer;">
            <i class="fas fa-stop-circle"></i> Emergency Stop
          </button>
        </div>
        
        <div id="destinationInfo" class="destination-info" style="display: none;">
          <i class="fas fa-flag-checkered"></i> Navigating to destination...
        </div>
      </div>
      
      <div class="panel">
        <h2 class="panel-title"><i class="fas fa-fire"></i> Real-Time Fire Data</h2>
        
        <div class="sensor-grid">
          <div class="sensor-card temp">
            <div class="sensor-label">Temperature</div>
            <div class="sensor-value" id="temperature">--</div>
            <div class="sensor-unit">°C</div>
          </div>
          <div class="sensor-card flame">
            <div class="sensor-label">Flame Sensor</div>
            <div class="sensor-value" id="flame">--</div>
            <div class="sensor-unit">value</div>
          </div>
          <div class="sensor-card distance">
            <div class="sensor-label">Obstacle</div>
            <div class="sensor-value" id="obstacle">--</div>
            <div class="sensor-unit">cm</div>
          </div>
          <div class="sensor-card humidity">
            <div class="sensor-label">Humidity</div>
            <div class="sensor-value" id="humidity">--</div>
            <div class="sensor-unit">%</div>
          </div>
        </div>
        
        <div class="radar-container">
          <canvas id="radarCanvas"></canvas>
        </div>
        
        <div class="stats-grid">
          <div class="stat-card">
            <div class="stat-label">Fire Status</div>
            <div class="stat-value" id="fireStatus">SAFE</div>
          </div>
          <div class="stat-card">
            <div class="stat-label">Fire Intensity</div>
            <div class="stat-value" id="fireIntensity">NONE</div>
          </div>
          <div class="stat-card">
            <div class="stat-label">AI Risk Score</div>
            <div class="stat-value" id="riskScore">0</div>
          </div>
          <div class="stat-card">
            <div class="stat-label">Satellites</div>
            <div class="stat-value" id="satellites">0</div>
          </div>
        </div>
        
        <div class="ai-stats">
          <span><i class="fas fa-brain"></i> Random Forest AI Active</span>
          <span id="trainingSamples" style="margin-left: 10px;">Samples: 0</span>
        </div>
        
        <div class="alert-panel" id="alertPanel">
          <div style="font-weight: 700; margin-bottom: 8px;"><i class="fas fa-bell"></i> Recent Alerts</div>
          <div id="alerts"></div>
        </div>
        
        <div id="manualControlPanel">
          <h3 style="margin: 10px 0; color: var(--info); font-size: 1rem;"><i class="fas fa-gamepad"></i> Manual Control</h3>
          <div class="manual-controls">
            <div></div>
            <button class="control-btn" id="forwardBtn" ontouchstart="startMove('forward')" ontouchend="stopMove()" onmousedown="startMove('forward')" onmouseup="stopMove()" onmouseleave="stopMove()">
              <i class="fas fa-arrow-up"></i>
            </button>
            <div></div>
            <button class="control-btn" id="leftBtn" ontouchstart="startMove('left')" ontouchend="stopMove()" onmousedown="startMove('left')" onmouseup="stopMove()" onmouseleave="stopMove()">
              <i class="fas fa-arrow-left"></i>
            </button>
            <button class="control-btn" id="backBtn" ontouchstart="startMove('back')" ontouchend="stopMove()" onmousedown="startMove('back')" onmouseup="stopMove()" onmouseleave="stopMove()">
              <i class="fas fa-arrow-down"></i>
            </button>
            <button class="control-btn" id="rightBtn" ontouchstart="startMove('right')" ontouchend="stopMove()" onmousedown="startMove('right')" onmouseup="stopMove()" onmouseleave="stopMove()">
              <i class="fas fa-arrow-right"></i>
            </button>
          </div>
        </div>
      </div>
    </div>
    
    <div class="panel" style="margin-top: 15px;">
      <h2 class="panel-title"><i class="fas fa-chart-line"></i> Fire Analytics & AI Predictions</h2>
      
      <div class="chart-container">
        <canvas id="tempChart"></canvas>
      </div>
      
      <div class="stats-grid">
        <div class="stat-card">
          <div class="stat-label">Data Points</div>
          <div class="stat-value" id="dataPoints">0</div>
        </div>
        <div class="stat-card">
          <div class="stat-label">Avg Temperature</div>
          <div class="stat-value" id="avgTemp">--°C</div>
        </div>
        <div class="stat-card">
          <div class="stat-label">Max Temperature</div>
          <div class="stat-value" id="maxTempHistory">--°C</div>
        </div>
        <div class="stat-card">
          <div class="stat-label">Uptime</div>
          <div class="stat-value" id="uptime">--</div>
        </div>
      </div>
      
      <div class="data-controls">
        <button class="data-btn download-btn" onclick="downloadData()"><i class="fas fa-download"></i> Download Data</button>
        <button class="data-btn clear-btn" onclick="clearData()"><i class="fas fa-trash"></i> Clear History</button>
      </div>
    </div>
    
    <div class="footer">
      <i class="fas fa-brain"></i> Powered by Random Forest AI | IGNISAID - Autonomous Fire Rescue Rover
    </div>
  </div>
  
  <audio id="alertSound" preload="auto">
    <source src="data:audio/wav;base64,UklGRlwAAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YVgAAABhbmT//////////////////////////////////////////////////w==" type="audio/wav">
  </audio>
  
  <div class="audio-alert" id="audioAlert">
    <i class="fas fa-exclamation-triangle"></i>
    <span id="alertMessage">Critical Fire Alert!</span>
  </div>

  <script src="https://unpkg.com/leaflet@1.7.1/dist/leaflet.js"></script>
  <script>
    let map = L.map('map').setView([12.945, 80.207], 16);
    
    const streetLayer = L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
      attribution: '© OpenStreetMap'
    });
    
    const satelliteLayer = L.tileLayer('https://{s}.google.com/vt/lyrs=s&x={x}&y={y}&z={z}', {
      maxZoom: 20,
      subdomains: ['mt0', 'mt1', 'mt2', 'mt3']
    });
    
    const terrainLayer = L.tileLayer('https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png', {
      attribution: '© OpenTopoMap'
    });
    
    const wildfireLayer = L.tileLayer('https://{s}.tile.thunderforest.com/landscape/{z}/{x}/{y}.png', {
      attribution: '© Thunderforest'
    });
    
    streetLayer.addTo(map);
    
    const robotIcon = L.divIcon({
      className: 'robot-marker',
      html: '<div style="background: #ff4444; width: 30px; height: 30px; border-radius: 50%; border: 3px solid white; box-shadow: 0 0 20px red; display: flex; align-items: center; justify-content: center;"><i class="fas fa-fire-extinguisher" style="color: white; font-size: 16px;"></i></div>',
      iconSize: [30, 30],
      iconAnchor: [15, 15]
    });
    
    let robotMarker = L.marker([12.945, 80.207], {icon: robotIcon}).addTo(map);
    let destinationMarker = null;
    let currentMode = 'manual';
    let pathPoints = [];
    let pathLine = null;
    
    const canvas = document.getElementById('radarCanvas');
    const ctx = canvas.getContext('2d');
    let tempChart;
    const alertSound = document.getElementById('alertSound');
    const audioAlert = document.getElementById('audioAlert');
    let lastAlertTime = 0;
    let alertCooldown = 5000;
    
    function drawRadar(radarData) {
      const w = canvas.width = canvas.clientWidth;
      const h = canvas.height = canvas.clientHeight;
      const centerX = w / 2;
      const centerY = h / 2;
      const maxRadius = Math.min(w, h) * 0.4;
      
      ctx.clearRect(0, 0, w, h);
      
      ctx.strokeStyle = '#00ff00';
      ctx.lineWidth = 1;
      ctx.globalAlpha = 0.2;
      
      for (let r = 1; r <= 4; r++) {
        ctx.beginPath();
        ctx.arc(centerX, centerY, maxRadius * r / 4, 0, Math.PI * 2);
        ctx.stroke();
      }
      
      for (let a = 0; a < 360; a += 30) {
        let rad = a * Math.PI / 180;
        ctx.beginPath();
        ctx.moveTo(centerX, centerY);
        ctx.lineTo(centerX + Math.cos(rad) * maxRadius, centerY + Math.sin(rad) * maxRadius);
        ctx.stroke();
      }
      
      let time = Date.now() / 1000;
      let sweepAngle = (time * 2) % (Math.PI * 2);
      ctx.beginPath();
      ctx.strokeStyle = '#00ff00';
      ctx.globalAlpha = 0.8;
      ctx.lineWidth = 2;
      ctx.moveTo(centerX, centerY);
      ctx.lineTo(centerX + Math.cos(sweepAngle) * maxRadius, centerY + Math.sin(sweepAngle) * maxRadius);
      ctx.stroke();
      
      if (radarData && radarData.points) {
        ctx.globalAlpha = 0.8;
        radarData.points.forEach(point => {
          if (point.detected && point.distance < 200) {
            let angle = (point.angle - 90) * Math.PI / 180;
            let distance = point.distance / 200 * maxRadius;
            let x = centerX + Math.cos(angle) * distance;
            let y = centerY + Math.sin(angle) * distance;
            
            ctx.beginPath();
            if (point.distance < 30) {
              ctx.fillStyle = '#ff0000';
            } else if (point.distance < 100) {
              ctx.fillStyle = '#ffff00';
            } else {
              ctx.fillStyle = '#00ff00';
            }
            ctx.arc(x, y, 5, 0, Math.PI * 2);
            ctx.fill();
          }
        });
      }
    }
    
    function playAlert(type, message) {
      let now = Date.now();
      if (now - lastAlertTime < alertCooldown) return;
      
      lastAlertTime = now;
      audioAlert.style.display = 'flex';
      document.getElementById('alertMessage').textContent = message;
      
      try {
        alertSound.play();
      } catch (e) {}
      
      setTimeout(() => {
        audioAlert.style.display = 'none';
      }, 3000);
    }
    
    function setMapLayer(layer) {
      map.eachLayer(layer => {
        if (layer instanceof L.TileLayer) {
          map.removeLayer(layer);
        }
      });
      
      if (layer === 'street') streetLayer.addTo(map);
      else if (layer === 'satellite') satelliteLayer.addTo(map);
      else if (layer === 'terrain') terrainLayer.addTo(map);
      else if (layer === 'wildfire') wildfireLayer.addTo(map);
      
      document.querySelectorAll('.map-btn').forEach(btn => btn.classList.remove('active'));
      event.target.classList.add('active');
    }
    
    function setMode(mode) {
      currentMode = mode;
      document.getElementById('autoBtn').classList.remove('active');
      document.getElementById('manualBtn').classList.remove('active');
      document.getElementById(mode + 'Btn').classList.add('active');
      
      fetch(`/mode?mode=${mode}`);
    }
    
    function startMove(direction) {
      fetch(`/manual?dir=${direction}&action=start`);
    }
    
    function stopMove() {
      fetch('/manual?dir=stop&action=stop');
    }
    
    function initChart() {
      const ctx = document.getElementById('tempChart').getContext('2d');
      tempChart = new Chart(ctx, {
        type: 'line',
        data: {
          labels: [],
          datasets: [{
            label: 'Temperature (°C)',
            data: [],
            borderColor: '#ff4444',
            backgroundColor: 'rgba(255,68,68,0.1)',
            tension: 0.4,
            fill: true,
            yAxisID: 'y'
          }, {
            label: 'Risk Score (%)',
            data: [],
            borderColor: '#9b59b6',
            backgroundColor: 'rgba(155,89,182,0.1)',
            tension: 0.4,
            yAxisID: 'y1',
            fill: true
          }]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          interaction: {
            mode: 'index',
            intersect: false
          },
          scales: {
            y: {
              type: 'linear',
              display: true,
              position: 'left',
              title: {
                display: true,
                text: 'Temperature (°C)'
              },
              min: 0,
              max: 100
            },
            y1: {
              type: 'linear',
              display: true,
              position: 'right',
              title: {
                display: true,
                text: 'Risk Score (%)'
              },
              min: 0,
              max: 100,
              grid: {
                drawOnChartArea: false
              }
            }
          },
          animation: {
            duration: 0
          }
        }
      });
    }
    
    setInterval(() => {
      fetch('/data').then(res => res.json()).then(data => {
        let tempElement = document.getElementById('temperature');
        tempElement.textContent = data.temperature.toFixed(1);
        
        tempElement.className = 'sensor-value';
        if (data.temperature > 60) tempElement.classList.add('temp-critical');
        else if (data.temperature > 50) tempElement.classList.add('temp-high');
        else if (data.temperature > 40) tempElement.classList.add('temp-warm');
        else if (data.temperature > 30) tempElement.classList.add('temp-warm');
        else if (data.temperature > 20) tempElement.classList.add('temp-cool');
        else tempElement.classList.add('temp-cold');
        
        let flameElement = document.getElementById('flame');
        flameElement.textContent = data.flame;
        if (data.flame < 500) {
          flameElement.className = 'sensor-value flame-critical';
        } else if (data.flame < 1000) {
          flameElement.className = 'sensor-value';
          flameElement.style.color = '#ff8844';
        } else if (data.flame < 2000) {
          flameElement.className = 'sensor-value';
          flameElement.style.color = '#ffcc44';
        } else {
          flameElement.className = 'sensor-value';
          flameElement.style.color = '#00ffaa';
        }
        
        document.getElementById('obstacle').textContent = data.obstacle;
        document.getElementById('humidity').textContent = data.humidity.toFixed(1);
        document.getElementById('fireStatus').textContent = data.fireStatus;
        document.getElementById('fireIntensity').textContent = data.fireIntensity;
        document.getElementById('satellites').textContent = data.sats;
        document.getElementById('riskScore').textContent = data.riskScore.toFixed(0);
        document.getElementById('trainingSamples').textContent = `Samples: ${data.trainingSamples || 0}`;
        
        let riskBadge = document.getElementById('fireRisk');
        riskBadge.textContent = data.fireRisk;
        riskBadge.className = 'fire-risk-badge';
        if (data.fireRisk === 'CRITICAL') riskBadge.classList.add('risk-critical');
        else if (data.fireRisk === 'HIGH') riskBadge.classList.add('risk-high');
        else if (data.fireRisk === 'MEDIUM') riskBadge.classList.add('risk-medium');
        else if (data.fireRisk === 'LOW') riskBadge.classList.add('risk-low');
        else riskBadge.classList.add('risk-minimal');
        
        if (data.fireRisk === 'CRITICAL' || data.temperature > 60 || data.flame < 500) {
          playAlert('CRITICAL', '🔥 CRITICAL FIRE DETECTED! Risk: ' + data.riskScore.toFixed(0) + '%');
        } else if (data.fireRisk === 'HIGH' || data.temperature > 50 || data.flame < 1000) {
          playAlert('HIGH', '⚠️ HIGH FIRE RISK!');
        }
        
        if (data.alerts && data.alerts.length > 0) {
          let alertsHtml = '';
          data.alerts.forEach(alert => {
            alertsHtml += `<div class="alert-item">
              <span class="alert-icon"><i class="fas fa-exclamation-circle"></i></span>
              <span class="alert-${alert.type.toLowerCase()}">${alert.message}</span>
              <span style="margin-left: auto; font-size: 0.7rem; color: #666;">${alert.time}</span>
            </div>`;
          });
          document.getElementById('alerts').innerHTML = alertsHtml;
        }
        
        robotMarker.setLatLng([data.lat, data.lng]);
        
        pathPoints.push([data.lat, data.lng]);
        if (pathPoints.length > 100) pathPoints.shift();
        
        if (pathLine) map.removeLayer(pathLine);
        pathLine = L.polyline(pathPoints, {color: '#ff4444', weight: 3}).addTo(map);
        map.panTo([data.lat, data.lng]);
        
        if (data.hasDestination) {
          document.getElementById('destinationInfo').style.display = 'block';
          if (data.destinationReached) {
            document.getElementById('destinationInfo').innerHTML = '<i class="fas fa-flag-checkered"></i> Destination Reached!';
            document.getElementById('destinationInfo').style.background = 'var(--success)';
          } else {
            let distance = data.distanceToDest;
            document.getElementById('destinationInfo').innerHTML = '<i class="fas fa-flag-checkered"></i> Distance: ' + distance.toFixed(1) + ' meters';
          }
        } else {
          document.getElementById('destinationInfo').style.display = 'none';
        }
        
        document.getElementById('dataPoints').textContent = data.logCount;
        document.getElementById('avgTemp').textContent = data.avgTemp.toFixed(1) + '°C';
        document.getElementById('maxTempHistory').textContent = data.maxTemp.toFixed(1) + '°C';
        
        let uptime = Math.floor(data.uptime / 1000);
        let hours = Math.floor(uptime / 3600);
        let minutes = Math.floor((uptime % 3600) / 60);
        let seconds = uptime % 60;
        document.getElementById('uptime').textContent = `${hours}h ${minutes}m ${seconds}s`;
        
        if (tempChart) {
          tempChart.data.labels = data.chartLabels;
          tempChart.data.datasets[0].data = data.tempHistory;
          tempChart.data.datasets[1].data = data.riskHistory;
          tempChart.update();
        }
        
        drawRadar(data.radar);
      });
    }, 1000);
    
    document.getElementById('setDestBtn').addEventListener('click', () => {
      if (currentMode !== 'auto') {
        alert('Switch to AUTO mode first!');
        return;
      }
      
      let dest = map.getCenter();
      if (destinationMarker) map.removeLayer(destinationMarker);
      
      const destIcon = L.divIcon({
        className: 'dest-marker',
        html: '<div style="background: #00ff00; width: 20px; height: 20px; border-radius: 50%; border: 3px solid white; box-shadow: 0 0 20px #00ff00;"></div>',
        iconSize: [20, 20],
        iconAnchor: [10, 10]
      });
      
      destinationMarker = L.marker([dest.lat, dest.lng], {icon: destIcon}).addTo(map);
      fetch(`/set-destination?lat=${dest.lat}&lng=${dest.lng}`);
    });
    
    document.getElementById('stopBtn').addEventListener('click', () => {
      fetch('/stop');
      if (destinationMarker) {
        map.removeLayer(destinationMarker);
        destinationMarker = null;
      }
    });
    
    function downloadData() {
      window.location.href = '/download';
    }
    
    function clearData() {
      if (confirm('Clear all history data?')) {
        fetch('/clear').then(() => {
          location.reload();
        });
      }
    }
    
    window.onload = initChart;
  </script>
</body>
</html>
)rawliteral";

  server.send(200, "text/html", html);
}

void handleData() {
  float distanceToDest = 0;
  if (hasDestination && gpsValid) {
    distanceToDest = TinyGPSPlus::distanceBetween(currentLat, currentLng, targetLat, targetLng);
  }
  
  float sumTemp = 0;
  float maxTemp = temperatureC;
  int validCount = 0;
  
  int start = 0;
  int end = logIndex;
  if (logIndex > 20) {
    start = logIndex - 20;
  }
  
  for (int i = start; i < end; i++) {
    int idx = i % MAX_LOG_ENTRIES;
    sumTemp += logBuffer[idx].temperature;
    if (logBuffer[idx].temperature > maxTemp) maxTemp = logBuffer[idx].temperature;
    validCount++;
  }
  float avgTemp = (validCount > 0) ? sumTemp / validCount : temperatureC;
  
  String chartLabels = "[";
  String tempHistory = "[";
  String riskHistory = "[";
  
  int chartStart = 0;
  int chartEnd = historyIndex;
  if (historyIndex > 20) {
    chartStart = historyIndex - 20;
  }
  
  for (int i = chartStart; i < chartEnd; i++) {
    int idx = i % MAX_HISTORY_POINTS;
    if (i > chartStart) {
      chartLabels += ",";
      tempHistory += ",";
      riskHistory += ",";
    }
    chartLabels += "\"" + String((historyBuffer[idx].timestamp / 1000) % 60) + "s\"";
    tempHistory += String(historyBuffer[idx].temperature);
    riskHistory += String(historyBuffer[idx].riskScore);
  }
  chartLabels += "]";
  tempHistory += "]";
  riskHistory += "]";
  
  String alertsJson = "[";
  int alertStart = 0;
  int alertEnd = alertCount;
  if (alertCount > 10) {
    alertStart = alertCount - 10;
  }
  for (int i = alertStart; i < alertEnd; i++) {
    int idx = i % MAX_ALERTS;
    if (i > alertStart) alertsJson += ",";
    alertsJson += "{\"type\":\"" + alerts[idx].type + "\",";
    alertsJson += "\"message\":\"" + alerts[idx].message + "\",";
    alertsJson += "\"time\":\"" + alerts[idx].time + "\"}";
  }
  alertsJson += "]";
  
  String json = "{";
  json += "\"lat\":" + String(currentLat, 6) + ",";
  json += "\"lng\":" + String(currentLng, 6) + ",";
  json += "\"speed\":" + String(currentSpeed) + ",";
  json += "\"course\":" + String(currentCourse) + ",";
  json += "\"sats\":" + String(currentSatellites) + ",";
  json += "\"altitude\":" + String(currentAltitude) + ",";
  json += "\"temperature\":" + String(temperatureC) + ",";
  json += "\"flame\":" + String(flameValue) + ",";
  json += "\"obstacle\":" + String(obstacleDistance) + ",";
  json += "\"humidity\":" + String(humidity) + ",";
  json += "\"mode\":\"" + modeStr + "\",";
  json += "\"dir\":\"" + currentDirection + "\",";
  json += "\"fireRisk\":\"" + fireRiskLevel + "\",";
  json += "\"riskScore\":" + String(fireRiskScore) + ",";
  json += "\"fireStatus\":\"" + getFireStatus() + "\",";
  json += "\"fireIntensity\":\"" + fireIntensity + "\",";
  json += "\"hasDestination\":" + String(hasDestination ? "true" : "false") + ",";
  json += "\"destinationReached\":" + String(destinationReached ? "true" : "false") + ",";
  json += "\"distanceToDest\":" + String(distanceToDest) + ",";
  json += "\"logCount\":" + String(logIndex) + ",";
  json += "\"avgTemp\":" + String(avgTemp) + ",";
  json += "\"maxTemp\":" + String(maxTemp) + ",";
  json += "\"uptime\":" + String(millis()) + ",";
  json += "\"trainingSamples\":" + String(trainingDataCount) + ",";
  json += "\"chartLabels\":" + chartLabels + ",";
  json += "\"tempHistory\":" + tempHistory + ",";
  json += "\"riskHistory\":" + riskHistory + ",";
  json += "\"alerts\":" + alertsJson + ",";
  
  json += "\"radar\":{\"points\":[";
  for (int i = 0; i < NUM_RADAR_POINTS; i++) {
    if (i > 0) json += ",";
    json += "{\"angle\":" + String(radarPoints[i].angle) + ",";
    json += "\"distance\":" + String(radarPoints[i].distance) + ",";
    json += "\"detected\":" + String(radarPoints[i].detected ? "true" : "false") + "}";
  }
  json += "]}";
  
  json += "}";
  server.send(200, "application/json", json);
}

void handleSetDestination() {
  if (server.hasArg("lat") && server.hasArg("lng")) {
    targetLat = server.arg("lat").toFloat();
    targetLng = server.arg("lng").toFloat();
    hasDestination = true;
    destinationReached = false;
    Serial.println("Destination set: " + String(targetLat, 6) + ", " + String(targetLng, 6));
    server.send(200, "text/plain", "Destination set!");
  } else {
    server.send(400, "text/plain", "Missing lat/lng");
  }
}

void handleStop() {
  stopMotors();
  hasDestination = false;
  destinationReached = false;
  obstacleDetected = false;
  manualForward = manualBackward = manualLeft = manualRight = false;
  Serial.println("Emergency stop!");
  server.send(200, "text/plain", "Stopped!");
}

void handleMode() {
  if (server.hasArg("mode")) {
    String mode = server.arg("mode");
    if (mode == "auto") {
      currentMode = AUTO;
      modeStr = "AUTO";
      stopMotors();
      Serial.println("Switched to AUTO mode");
    } else if (mode == "manual") {
      currentMode = MANUAL;
      modeStr = "MANUAL";
      stopMotors();
      Serial.println("Switched to MANUAL mode");
    }
    server.send(200, "text/plain", "Mode changed to " + mode);
  } else {
    server.send(400, "text/plain", "Missing mode");
  }
}

void handleManualControl() {
  if (server.hasArg("dir") && server.hasArg("action")) {
    String dir = server.arg("dir");
    String action = server.arg("action");
    
    if (action == "start") {
      if (dir == "forward") {
        manualForward = true;
        manualBackward = manualLeft = manualRight = false;
      } else if (dir == "back") {
        manualBackward = true;
        manualForward = manualLeft = manualRight = false;
      } else if (dir == "left") {
        manualLeft = true;
        manualForward = manualBackward = manualRight = false;
      } else if (dir == "right") {
        manualRight = true;
        manualForward = manualBackward = manualLeft = false;
      }
    } else {
      manualForward = manualBackward = manualLeft = manualRight = false;
    }
    server.send(200, "text/plain", "OK");
  } else {
    server.send(400, "text/plain", "Missing parameters");
  }
}

void handleDownloadData() {
  String csvData = generateCSVData();
  server.sendHeader("Content-Disposition", "attachment; filename=ignisaid_ai_fire_data.csv");
  server.send(200, "text/csv", csvData);
}

void handleClearData() {
  logIndex = 0;
  historyIndex = 0;
  alertCount = 0;
  trainingDataCount = 0;
  Serial.println("All data cleared");
  server.send(200, "text/plain", "Data cleared");
}

void handleGetHistory() {
  String json = "{\"labels\":[";
  
  int start = 0;
  int end = historyIndex;
  if (historyIndex > 20) {
    start = historyIndex - 20;
  }
  
  for (int i = start; i < end; i++) {
    if (i > start) json += ",";
    json += "\"" + String(i) + "\"";
  }
  json += "],\"temperatures\":[";
  
  for (int i = start; i < end; i++) {
    int idx = i % MAX_HISTORY_POINTS;
    if (i > start) json += ",";
    json += String(historyBuffer[idx].temperature);
  }
  json += "]}";
  
  server.send(200, "application/json", json);
}
