import sys
import io
from brainflow.board_shim import BoardShim, BrainFlowInputParams, BoardIds
from brainflow.data_filter import DataFilter, FilterTypes
from pyqtgraph.Qt import QtCore, QtWidgets, QtGui
import pyqtgraph as pg
import numpy as np
import csv
from datetime import datetime
import time
import os

# === Configuration ===
class Config:
    SAMPLING_RATE = 200               # Original sampling rate (Hz)
    LOGGING_RATE = 50                 # Reduced logging rate (Hz)
    DOWNSAMPLE_FACTOR = SAMPLING_RATE // LOGGING_RATE
    DISPLAY_SECONDS = 10              # Duration to display (seconds) - increased for better visualization
    BUFFER_SIZE = SAMPLING_RATE * DISPLAY_SECONDS
    SMOOTH_WINDOW_MS = 500            # aEEG smoothing window in milliseconds
    SMOOTH_WINDOW = int(SMOOTH_WINDOW_MS * SAMPLING_RATE / 1000)
    MIN_PROCESSING_SAMPLES = max(SMOOTH_WINDOW * 2, 256)
    CHANNELS = [1, 2]                 # EEG channels to use
    MAC = 'EE:C9:01:53:7D:3A'         # Ganglion MAC address
    PORT = 'COM3'                     # Serial port
    SKIP_SECONDS = 5                  # Initial stabilization period
    BANDPASS_LOW = 2.0                # aEEG bandpass low cutoff (Hz)
    BANDPASS_HIGH = 15.0              # aEEG bandpass high cutoff (Hz)
    BANDPASS_ORDER = 4                # Filter order
    PLOT_RANGE = (0, 20)              # aEEG plot range (μV)
    EEG_PLOT_RANGE = (-100, 100)      # Raw EEG plot range (μV)

# === EEG Board Setup ===
def setup_board():
    BoardShim.release_all_sessions()
    params = BrainFlowInputParams()
    params.mac_address = Config.MAC
    params.serial_port = Config.PORT
    
    try:
        board = BoardShim(BoardIds.GANGLION_BOARD.value, params)
        board.prepare_session()
        board.start_stream()
        return board
    except Exception as e:
        print(f"Board initialization failed: {str(e)}")
        sys.exit(1)

# === aEEG Processing ===
def compute_aeeg(signal):
    """Process EEG signal to aEEG with proper handling"""
    if len(signal) < Config.SMOOTH_WINDOW:
        return np.array([])

    signal = np.copy(signal.astype(np.float64))
    
    try:
        DataFilter.perform_bandpass(
            signal, 
            Config.SAMPLING_RATE, 
            Config.BANDPASS_LOW, 
            Config.BANDPASS_HIGH, 
            Config.BANDPASS_ORDER, 
            FilterTypes.BUTTERWORTH.value, 
            0
        )
    except Exception as e:
        print(f"Filtering error: {str(e)}")
        return np.array([])
    
    rectified = np.abs(signal)
    window = np.ones(Config.SMOOTH_WINDOW) / Config.SMOOTH_WINDOW
    smoothed = np.convolve(rectified, window, mode='valid')
    return smoothed

# === Data Logging ===
class DataLogger:
    def __init__(self):
        self.log_file = None
        self.writer = None
        self.create_time = None
        self.create_new_log()
    
    def create_new_log(self):
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        filename = f"aEEG_log_{timestamp}.csv"
        
        if self.log_file and not self.log_file.closed:
            self.log_file.close()
        
        try:
            self.log_file = open(filename, 'w', encoding='utf-8', newline='')
            self.writer = csv.writer(self.log_file)
            self.writer.writerow(["Time", "EEG1 (μV)", "EEG2 (μV)", "aEEG (μV)", "Note"])
        except UnicodeEncodeError:
            self.log_file = open(filename, 'w', encoding='ascii', newline='')
            self.writer = csv.writer(self.log_file)
            self.writer.writerow(["Time", "EEG1 (uV)", "EEG2 (uV)", "aEEG (uV)", "Note"])
        
        self.create_time = time.time()
    
    def log_data(self, timestamp, eeg1, eeg2, aeeg, note=""):
        if self.writer:
            dt = datetime.fromtimestamp(timestamp)
            time_str = dt.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            try:
                self.writer.writerow([time_str, f"{eeg1:.2f}", f"{eeg2:.2f}", f"{aeeg:.2f}", note])
                self.log_file.flush()
            except UnicodeEncodeError:
                safe_note = note.encode('ascii', 'replace').decode('ascii')
                self.writer.writerow([time_str, f"{eeg1:.2f}", f"{eeg2:.2f}", f"{aeeg:.2f}", safe_note])
                self.log_file.flush()
    
    def close(self):
        if self.log_file and not self.log_file.closed:
            self.log_file.close()

# === Main Application ===
class EEGApp(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        
        self.board = setup_board()
        self.logger = DataLogger()
        self.paused = False
        self.skip_until = time.time() + Config.SKIP_SECONDS
        
        # Initialize buffers
        self.eeg1_buffer = np.zeros(Config.BUFFER_SIZE)
        self.eeg2_buffer = np.zeros(Config.BUFFER_SIZE)
        self.aeeg_buffer = np.zeros(Config.BUFFER_SIZE)
        self.buffer_index = 0
        self.raw_eeg_buffer = np.array([])
        
        # Track the last position we plotted
        self.last_plot_position = 0
        
        # Setup UI
        self.init_ui()
        
        # Start update timer
        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.update)
        self.timer.start(1000 // Config.LOGGING_RATE)
    
    def init_ui(self):
        self.setWindowTitle("EEG and aEEG Viewer")
        self.resize(1000, 700)
        layout = QtWidgets.QVBoxLayout(self)
        
        # EEG Channel 1 Plot
        self.plot_eeg1 = pg.PlotWidget(title="EEG Channel 1 (μV)")
        self.plot_eeg1.setYRange(*Config.EEG_PLOT_RANGE)
        self.curve_eeg1 = self.plot_eeg1.plot(pen='c')
        layout.addWidget(self.plot_eeg1)
        
        # EEG Channel 2 Plot
        self.plot_eeg2 = pg.PlotWidget(title="EEG Channel 2 (μV)")
        self.plot_eeg2.setYRange(*Config.EEG_PLOT_RANGE)
        self.curve_eeg2 = self.plot_eeg2.plot(pen='m')
        layout.addWidget(self.plot_eeg2)
        
        # aEEG Plot - now shows continuous progression
        self.plot_aeeg = pg.PlotWidget(title=f"aEEG ({Config.BANDPASS_LOW}-{Config.BANDPASS_HIGH} Hz, μV)")
        self.plot_aeeg.setYRange(*Config.PLOT_RANGE)
        self.curve_aeeg = self.plot_aeeg.plot(pen='y')
        
        # Threshold lines
        line_5 = pg.InfiniteLine(pos=5, angle=0, pen=pg.mkPen('r', style=QtCore.Qt.DashLine))
        line_10 = pg.InfiniteLine(pos=10, angle=0, pen=pg.mkPen('y', style=QtCore.Qt.DashLine))
        self.plot_aeeg.addItem(line_5)
        self.plot_aeeg.addItem(line_10)
        
        # Status indicator
        self.indicator = pg.TextItem(text='●', color='g', anchor=(0.5, 0.5))
        self.indicator.setFont(QtGui.QFont("Arial", 24))
        self.plot_aeeg.addItem(self.indicator)
        self.indicator.setPos(Config.BUFFER_SIZE * 0.9, Config.PLOT_RANGE[1] * 0.9)
        layout.addWidget(self.plot_aeeg)
        
        # Control buttons
        self.pause_button = QtWidgets.QPushButton("Pause")
        self.pause_button.clicked.connect(self.toggle_pause)
        layout.addWidget(self.pause_button)
    
    def toggle_pause(self):
        self.paused = not self.paused
        self.pause_button.setText("Resume" if self.paused else "Pause")
        
        if self.paused:
            self.logger.close()
        else:
            self.logger.create_new_log()
            self.skip_until = time.time() + Config.SKIP_SECONDS
    
    def update(self):
        if self.paused:
            return
        
        try:
            # Get new data
            samples_needed = Config.DOWNSAMPLE_FACTOR
            data = self.board.get_current_board_data(samples_needed)
            
            if data.shape[1] < samples_needed:
                return
            
            # Process channels
            ch1 = data[Config.CHANNELS[0], :]
            ch2 = data[Config.CHANNELS[1], :]
            diff = ch1 - ch2
            
            # Update raw buffer
            self.raw_eeg_buffer = np.concatenate((self.raw_eeg_buffer, diff))
            
            # Update display buffers (raw EEG)
            self.eeg1_buffer = np.roll(self.eeg1_buffer, -len(ch1))
            self.eeg1_buffer[-len(ch1):] = ch1
            self.eeg2_buffer = np.roll(self.eeg2_buffer, -len(ch2))
            self.eeg2_buffer[-len(ch2):] = ch2
            
            # Process aEEG when we have enough data
            if len(self.raw_eeg_buffer) >= Config.MIN_PROCESSING_SAMPLES:
                to_process = self.raw_eeg_buffer[-Config.MIN_PROCESSING_SAMPLES:]
                aeeg_chunk = compute_aeeg(to_process)
                
                if len(aeeg_chunk) > 0:
                    # Determine how many new aEEG points we have
                    new_points = len(aeeg_chunk)
                    
                    # Shift buffer and add new points
                    self.aeeg_buffer = np.roll(self.aeeg_buffer, -new_points)
                    self.aeeg_buffer[-new_points:] = aeeg_chunk
                    
                    # Update last plot position
                    self.last_plot_position += new_points
                    
                    # Log data
                    timestamp = time.time()
                    note = "startup" if timestamp < self.skip_until else ""
                    self.logger.log_data(
                        timestamp,
                        np.mean(ch1),
                        np.mean(ch2),
                        np.mean(aeeg_chunk),
                        note
                    )
            
            # Update plots - show the most recent data without repetition
            self.curve_eeg1.setData(self.eeg1_buffer)
            self.curve_eeg2.setData(self.eeg2_buffer)
            
            # For aEEG, only show new data since last update
            display_data = self.aeeg_buffer[-self.last_plot_position:] if self.last_plot_position > 0 else self.aeeg_buffer
            self.curve_aeeg.setData(display_data)
            
            # Update status indicator
            recent_aeeg = display_data[-Config.SMOOTH_WINDOW:] if len(display_data) > Config.SMOOTH_WINDOW else display_data
            mean_val = np.mean(recent_aeeg) if len(recent_aeeg) > 0 else 0
            
            if mean_val < 5:
                self.indicator.setColor('r')
            elif mean_val < 10:
                self.indicator.setColor('y')
            else:
                self.indicator.setColor('g')
                
        except Exception as e:
            print(f"Error in update loop: {str(e)}")
    
    def closeEvent(self, event):
        self.timer.stop()
        self.logger.close()
        try:
            self.board.stop_stream()
            self.board.release_session()
        except Exception as e:
            print(f"Error during cleanup: {str(e)}")
        event.accept()

# === Main Execution ===
if __name__ == "__main__":
    app = QtWidgets.QApplication([])
    app.setStyle('Fusion')
    
    # Set dark theme
    palette = QtGui.QPalette()
    palette.setColor(QtGui.QPalette.Window, QtGui.QColor(53, 53, 53))
    palette.setColor(QtGui.QPalette.WindowText, QtCore.Qt.white)
    app.setPalette(palette)
    
    window = EEGApp()
    window.show()
    app.exec_()