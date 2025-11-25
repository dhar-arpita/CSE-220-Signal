import numpy as np
import matplotlib.pyplot as plt

n = 50
samples = np.arange(n) 
sampling_rate = 100
wave_velocity = 8000

# Generate signal_A and signal_B with random shifts
def generate_signals(frequency=5):
    noise_freqs = [15, 30, 45]  # Default noise frequencies in Hz
    amplitudes = [0.5, 0.3, 0.1]  # Default noise amplitudes
    noise_freqs2 = [10, 20, 40]
    amplitudes2 = [0.3, 0.2, 0.1]
    
    dt = 1 / sampling_rate  # Sampling interval in seconds
    time = samples * dt  # Time points corresponding to each sample
    
    original_signal = np.sin(2 * np.pi * frequency * time)  # Original clean signal

    # Adding noise
    noise_for_signal_A = sum(amplitude * np.sin(2 * np.pi * noise_freq * time)
                             for noise_freq, amplitude in zip(noise_freqs, amplitudes))
    noise_for_signal_B = sum(amplitude * np.sin(2 * np.pi * noise_freq * time)
                             for noise_freq, amplitude in zip(noise_freqs2, amplitudes2))
    signal_A = original_signal + noise_for_signal_A
    noisy_signal_B = signal_A + noise_for_signal_B
 
    # Applying random shift
    shift_samples = np.random.randint(-n // 2, n // 2)  # Random shift
    print(f"Shift Samples: {shift_samples}")
    signal_B = np.roll(noisy_signal_B, shift_samples)
    
    return signal_A, signal_B

# DFT calculation
def dft(signal):
    N = len(signal)
    dft_result = np.zeros(N, dtype=complex)
    for k in range(N):
        for n in range(N):
            dft_result[k]+=signal[n]*np.exp(-2j*np.pi*k*n/N)
    return dft_result

# IDFT calculation
def idft(spectrum):
    N = len(spectrum)
    idft_result = np.zeros(N, dtype=complex)
    for n in range(N):
        for k in range(N):
            idft_result[n]+=spectrum[k]*np.exp(2j*np.pi*k*n/N)
        idft_result[n] /= N
    return idft_result.real

# Cross-correlation calculation
def cross_correlation(signal_a, signal_b):
    dft_a = dft(signal_a)
    dft_b = dft(signal_b)
    conjugate_b = np.conj(dft_b)
    product = dft_a * conjugate_b
    correlation = idft(product)
    return correlation

# Find the lag
def find_lag(correlation):
   
    lag = np.argmax(correlation)
    if lag <= len(correlation) // 2:
      return lag
    else:
      return lag - len(correlation)

# Calculate distance
def calculate_distance(lag, sampling_rate, wave_velocity):
    distance = (abs(lag)/sampling_rate)*wave_velocity
    return distance 

if __name__ == "__main__":
    signal_a, signal_b = generate_signals()

    

    plt.figure(figsize=(12, 6))
    plt.stem(samples, signal_a, label="Signal A")
    plt.title("Signal A")
    plt.xlabel("Samples")
    plt.ylabel("Amplitude")
    plt.legend()
    plt.grid()
    plt.show()  


    signal_a_dft = dft(signal_a)
    plt.figure(figsize=(12, 6))
    plt.stem(np.abs(signal_a_dft), label="Magnitude Spectrum of Signal A")
    plt.title("Magnitude Spectrum of Signal A")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude")
    plt.legend()
    plt.grid()
    plt.show()

   
    plt.figure(figsize=(12, 6))
    plt.stem(samples, signal_b, label="Signal B")
    plt.title("Signal B")
    plt.xlabel("Samples")
    plt.ylabel("Amplitude")
    plt.legend()
    plt.grid()
    plt.show()  


    signal_b_dft = dft(signal_b)
    plt.figure(figsize=(12, 6))
    plt.stem(np.abs(signal_b_dft), label="Magnitude Spectrum of Signal B")
    plt.title("Magnitude Spectrum of Signal B")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude")
    plt.legend()
    plt.grid()
    plt.show()

    
    correlation = cross_correlation(signal_a, signal_b)
    lag = find_lag(correlation)
    print(f"Detected Lag (in samples): {lag}")
    distance = calculate_distance(lag, sampling_rate, wave_velocity)
    print(f"Estimated Distance (meters): {distance}")
    
    lag_range = np.arange(-len(correlation) // 2, len(correlation) // 2)

    plt.figure(figsize=(12, 6))
    plt.stem(lag_range, correlation, label="Cross-Correlation")
    plt.axvline(x=lag, color='r', linestyle='--', label=f"Lag: {lag}")
    plt.title("Cross-Correlation Function")
    plt.xlabel("Lag (samples)")
    plt.ylabel("Correlation")
    plt.legend()
    plt.grid()
    plt.show()  
