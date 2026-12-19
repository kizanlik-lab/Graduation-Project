import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, correlate
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

mp_files = {'Erdem-H1': 'Erdem2_Hareket1_12-05-2026_17-05-46.csv',
            'Erdem-H2': 'Erdem2_Hareket2_12-05-2026_17-05-46.csv',
            'Erdem-H3': 'Erdem2_Hareket3_12-05-2026_17-05-46.csv',
            'Can-H1': 'can1_Hareket1_07-05-2026_20-20-09.csv',
            'Can-H2': 'can1_Hareket2_07-05-2026_20-20-09.csv',
            'Can-H3': 'can1_Hareket3_07-05-2026_20-20-09.csv',
            'Doruk1-H1': 'Doruk1_Hareket1_12-05-2026_17-30-06.csv',
            'Doruk1-H2': 'Doruk1_Hareket2_12-05-2026_17-30-06.csv',
            'Doruk1-H3': 'Doruk1_Hareket2_12-05-2026_17-30-06.csv',
            'Doruk2-H1': 'Doruk2_Hareket1_12-05-2026_17-34-23.csv',
            'Doruk2-H2': 'Doruk2_Hareket2_12-05-2026_17-34-23.csv',
            'Doruk2-H3': 'Doruk2_Hareket3_12-05-2026_17-34-23.csv',
            'Eray1-H1': 'Eray1_Hareket1_12-05-2026_17-40-17.csv',
            'Eray1-H2': 'Eray1_Hareket2_12-05-2026_17-40-17.csv',
            'Eray1-H3': 'Eray1_Hareket3_12-05-2026_17-40-17.csv',
            'Eray2-H1': 'Eray2_Hareket1_12-05-2026_17-44-34.csv',
            'Eray2-H2': 'Eray2_Hareket2_12-05-2026_17-44-34.csv',
            'Eray2-H3': 'Eray2_Hareket3_12-05-2026_17-44-34.csv'}
sens_files = {'Erdem-H1': 'sensors_Erdem2_Hareket1_12-05-2026_17-05-46.csv',
              'Erdem-H2': 'sensors_Erdem2_Hareket2_12-05-2026_17-05-46.csv',
              'Erdem-H3': 'sensors_Erdem2_Hareket3_12-05-2026_17-05-46.csv',
              'Can-H1': 'sensors_can1_Hareket1_07-05-2026_20-20-09.csv',
              'Can-H2': 'sensors_can1_Hareket2_07-05-2026_20-20-09.csv',
              'Can-H3': 'sensors_can1_Hareket3_07-05-2026_20-20-09.csv',
              'Doruk1-H1': 'sensors_Doruk1_Hareket1_12-05-2026_17-30-06.csv',
              'Doruk1-H2': 'sensors_Doruk1_Hareket2_12-05-2026_17-30-06.csv',
              'Doruk1-H3': 'sensors_Doruk1_Hareket3_12-05-2026_17-30-06.csv',
              'Doruk2-H1': 'sensors_Doruk2_Hareket1_12-05-2026_17-34-23.csv',
              'Doruk2-H2': 'sensors_Doruk2_Hareket2_12-05-2026_17-34-23.csv',
              'Doruk2-H3': 'sensors_Doruk2_Hareket3_12-05-2026_17-34-23.csv',
              'Eray1-H1': 'sensors_Eray1_Hareket1_12-05-2026_17-40-17.csv',
              'Eray1-H2': 'sensors_Eray1_Hareket2_12-05-2026_17-40-17.csv',
              'Eray1-H3': 'sensors_Eray1_Hareket3_12-05-2026_17-40-17.csv',
              'Eray2-H1': 'sensors_Eray2_Hareket1_12-05-2026_17-44-34.csv',
              'Eray2-H2': 'sensors_Eray2_Hareket2_12-05-2026_17-44-34.csv',
              'Eray2-H3': 'sensors_Eray2_Hareket3_12-05-2026_17-44-34.csv'}


def butter_lowpass_filter(data, cutoff, fs, order=4):
    nyq = 0.5 * fs
    b, a = butter(order, cutoff / nyq, btype='low')
    return filtfilt(b, a, data, axis=0)


def robust_analyze_and_sync(movement):
    # 1. Data Reading
    mp_df = pd.read_csv(mp_files[movement])
    sens_df = pd.read_csv(sens_files[movement])
    sens_df = sens_df[sens_df['time_recv'] > 0].copy()

    sens_df['Time_Norm'] = sens_df['time_recv'] - sens_df['time_recv'].min()
    mp_df['Time_Norm'] = mp_df['Time'] - mp_df['Time'].min()

    fs = 1.0 / np.mean(np.diff(sens_df['Time_Norm']))
    if fs < 1 or np.isinf(fs): fs = 30

    # Sensor Filtering for Noise
    acc1 = butter_lowpass_filter(sens_df[['ax1', 'ay1', 'az1']].values, 2.0, fs)
    acc2 = butter_lowpass_filter(sens_df[['ax2', 'ay2', 'az2']].values, 2.0, fs)

    # Time Synchronization
    # Joint Time Axis (30 Hz)
    max_time = min(sens_df['Time_Norm'].max(), mp_df['Time_Norm'].max())
    time_grid = np.arange(0, max_time, 1 / 30.0)

    ay1_interp = np.interp(time_grid, sens_df['Time_Norm'], acc1[:, 1])
    mp_shoulder_interp = np.interp(time_grid, mp_df['Time_Norm'], mp_df['Left_Shoulder_Angle'])

    ay1_norm = ay1_interp - np.mean(ay1_interp)
    mp_norm = mp_shoulder_interp - np.mean(mp_shoulder_interp)

    # Cross-Correlation
    xcorr = correlate(ay1_norm, mp_norm, mode='full')
    lags = np.arange(-len(ay1_norm) + 1, len(ay1_norm))

    lag_pos = lags[np.argmax(xcorr)]
    lag_neg = lags[np.argmin(xcorr)]

    shift_pos = lag_pos * (1 / 30.0)
    shift_neg = lag_neg * (1 / 30.0)

    # Choosing High Correlation
    mp_test_pos = np.interp(time_grid, mp_df['Time_Norm'] + shift_pos, mp_df['Left_Shoulder_Angle'])
    mp_test_neg = np.interp(time_grid, mp_df['Time_Norm'] + shift_neg, mp_df['Left_Shoulder_Angle'])

    corr_pos, _ = pearsonr(ay1_interp, mp_test_pos)
    corr_neg, _ = pearsonr(ay1_interp, mp_test_neg)

    shift_sec = shift_pos if abs(corr_pos) > abs(corr_neg) else shift_neg
    print(
        f"{movement} Exact Time Shift: {shift_sec:.3f} seconds (Correlation Reference: {max(abs(corr_pos), abs(corr_neg)):.2f})")

    # 3. MadiaPipe Latency Shifting
    shifted_mp_time = mp_df['Time_Norm'] + shift_sec
    mp_elbow_sync = np.interp(sens_df['Time_Norm'], shifted_mp_time, mp_df['Left_Shoulder_Elbow_Angle'])
    mp_shoulder_sync = np.interp(sens_df['Time_Norm'], shifted_mp_time, mp_df['Left_Shoulder_Angle'])

    # 4. Advance 3D Model Calibration (No Discontinuity/Gimbal Lock)
    X_raw = np.column_stack([acc1[:, 0], acc1[:, 1], acc1[:, 2],
                             acc2[:, 0], acc2[:, 1], acc2[:, 2]])

    model_elbow = make_pipeline(PolynomialFeatures(2), Ridge(alpha=10.0))
    model_shoulder = make_pipeline(PolynomialFeatures(2), Ridge(alpha=10.0))

    model_elbow.fit(X_raw, mp_elbow_sync)
    model_shoulder.fit(X_raw, mp_shoulder_sync)

    final_pred_elbow = model_elbow.predict(X_raw)
    final_pred_shoulder = model_shoulder.predict(X_raw)

    final_corr_e, _ = pearsonr(final_pred_elbow, mp_elbow_sync)
    final_corr_s, _ = pearsonr(final_pred_shoulder, mp_shoulder_sync)

    # 5. Graphics
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    fig.suptitle(f'{movement} -Calibration & Synchronization\n(Latency: {shift_sec:.2f} sn)', fontsize=14)

    ax1.plot(sens_df['Time_Norm'], mp_elbow_sync, label='MediaPipe (Reference)', color='red', linewidth=2)
    ax1.plot(sens_df['Time_Norm'], final_pred_elbow, label='Sensor (3D Space)', color='blue', linestyle='--',
             linewidth=2)
    ax1.set_title(f'Elbow Angle (Correlation: {final_corr_e:.3f})')
    ax1.set_xlabel('Time (second)')
    ax1.set_ylabel('Angle (degree)')
    ax1.legend()
    ax1.grid(True)

    ax2.plot(sens_df['Time_Norm'], mp_shoulder_sync, label='MediaPipe (Reference)', color='red', linewidth=2)
    ax2.plot(sens_df['Time_Norm'], final_pred_shoulder, label='Sensor (3D Space)', color='blue', linestyle='--',
             linewidth=2)
    ax2.set_title(f'Shoulder Angle (Correlation: {final_corr_s:.3f})')
    ax2.set_xlabel('Time (second)')
    ax2.set_ylabel('Angle (degree)')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(f'{movement}_Grafik.png', dpi=300)
    plt.close()

for m in ['Erdem-H1', 'Erdem-H2', 'Erdem-H3', 'Can-H1', 'Can-H2', 'Can-H3', 'Doruk1-H1', 'Doruk1-H2', 'Doruk1-H3', 'Doruk2-H1', 'Doruk2-H2', 'Doruk2-H3', 'Eray1-H1', 'Eray1-H2', 'Eray1-H3', 'Eray2-H1', 'Eray2-H2', 'Eray2-H3']:
    robust_analyze_and_sync(m)