# Three predeclared annotated outputs

The examples use the first three held-out starts and training seed 42; none were selected for their outcome.

## Output 1: evaluation seed 43000

Initial FP32 return: -1443.94. Trained returns: FP32 -122.94; 8-bit QAT -124.31; 4-bit QAT -122.12.
All policies receive the same initial physical state. These are individual episodes, not success-rate estimates.

- FP32: first torque 0.3955; at step 150, angle 2.38°, angular velocity -0.0000 rad/s, torque -0.2080, reward -0.001775.
- 8-bit QAT: first torque -0.9219; at step 150, angle -6.96°, angular velocity 0.0000 rad/s, torque 0.6055, reward -0.015105.
- 4-bit QAT: first torque -0.9549; at step 150, angle 3.29°, angular velocity 0.0000 rad/s, torque -0.2871, reward -0.003382.

## Output 2: evaluation seed 43001

Initial FP32 return: -1438.65. Trained returns: FP32 -116.52; 8-bit QAT -118.93; 4-bit QAT -116.74.
All policies receive the same initial physical state. These are individual episodes, not success-rate estimates.

- FP32: first torque -1.9890; at step 150, angle 2.38°, angular velocity -0.0000 rad/s, torque -0.2080, reward -0.001775.
- 8-bit QAT: first torque -1.9925; at step 150, angle -6.96°, angular velocity 0.0000 rad/s, torque 0.6055, reward -0.015105.
- 4-bit QAT: first torque -1.9981; at step 150, angle 3.29°, angular velocity 0.0000 rad/s, torque -0.2871, reward -0.003382.

## Output 3: evaluation seed 43002

Initial FP32 return: -1301.05. Trained returns: FP32 -125.76; 8-bit QAT -126.47; 4-bit QAT -123.70.
All policies receive the same initial physical state. These are individual episodes, not success-rate estimates.

- FP32: first torque -1.7142; at step 150, angle 2.38°, angular velocity -0.0000 rad/s, torque -0.2080, reward -0.001775.
- 8-bit QAT: first torque 1.8496; at step 150, angle -6.96°, angular velocity -0.0000 rad/s, torque 0.6055, reward -0.015105.
- 4-bit QAT: first torque -0.0854; at step 150, angle 3.29°, angular velocity -0.0000 rad/s, torque -0.2871, reward -0.003382.
