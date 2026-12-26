## Autonomous Whoop

* **Whoop**: Air75

* **Radio**: TX16S (Mac → USB → Raspberry Pi Pico → TX16S trainer port → ELRS → Air75) 

* **Analog signal**: TP-link AC1300 using a [MacOS-patched version](https://github.com/juliensnz/goggles3-analog) of [Kepyur](https://github.com/gilankpam/kepyur)  (FPV frames for gate detector: Air75's analog camera → TP-Link + Kepyur → Mac → Gate Detector)

* **IMU data**: Air75 II → ExpressLRS → TX16S → USB → Mac → Estimator

### Steps:

1. Detector (CN) finds gate corners by traking FPV frames and returning 4 pixel coordinates of each detected gate opening.
2. Based on the gate's dimensions / analog image, estimate gate's distance, direction, oritentation relative to camera.
3. State estimator combines IMU + gate measurement → IMU data + what gate it is approaching + gates leaving frame = gate locations + how to fly them.
4. Lastly, policy chooses  next command (velocity, tilt, rotation, next gates, previous command, how old gate estimates are, etc).
