![Uploading gpmac.png…]()
# Development of Electromyography (EMG) System of Dynamic Arm Support for Duchenne Muscular Dystrophy (DMD) Patients
**Hacettepe University - ELE401/ELE402 Graduation Project I/II**

This repository contains the studies done by owner of it. Multiple senior students had contribution on the project over a 3 to 4 years and 
the studies done at terms Fall 25 and Spring 26. 

## Project Overview
- A dynamic arm support exoskeleton system for DMD patients with telerehabilitation capabilities.
- Dual STM32 Nucleo boards (F446RE at 1 kHz for EMG, F767ZI at 70 Hz for IMU/FSR) with SPI sensor links and UART/DMA streaming.
- Multi-modal sensor suite combining EMG, IMU, and FSR channels for motion and effort tracking.
- ESP32 dual-core wireless bridge transferring packets over Wi-Fi/TCP to a Python desktop application and server.
- Hybrid LSTM-SVM movement-intention classifier achieving 95% accuracy across four arm-motion classes.
- MediaPipe pose tracking with DTW-based session scoring and OptiTrack 3D motion-capture validation.
- Planned three-layer control upgrade integrating NVIDIA Jetson Nano AI inference with NEMA 23 gearbox steppers.
- Custom 5V/9V power distribution PCB, 3D-printed enclosures, and multi-level E-Stop, watchdog, and limit safeguards.
- Estimated prototype hardware cost of ~530–1,050 USD (midpoint ~750 USD), earning third place at the faculty exhibition.

## Files
- `Logbooks`: Contains weekly entries of both terms.
- `Reports`: Final term reports of both terms.
- `movement_correlation_analysis`: Correlation analysis between MediaPipe Angle Data and Raw IMU Sensors (Coworked with Erdem Yalçın).
- `Statistical Classification Report`: A data classification study done on old data extracted by old senior students. It answers two question: "Does the data extracted are correct?" and "Does less complex (compare to ML approaches) methods can help classification of our movement set?".
