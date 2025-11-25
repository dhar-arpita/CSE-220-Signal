import numpy as np
import matplotlib.pyplot as plt


x_values = np.linspace(-10, 10, 1000)  
functions = {
    "Parabolic": np.where((x_values >= -2) & (x_values <= 2), x_values**2, 0),
    "Triangular": np.where((x_values >= -2) & (x_values <= 2), 1 - np.abs(x_values)/2, 0),
    "Sawtooth": np.where((x_values >= -2) & (x_values <= 2), (x_values+2)/2, 0),
    "Rectangular": np.where((x_values >= -2) & (x_values <= 2), 1, 0)
}

# Fourier Transform Function
def fourier_transform(signal, frequencies, sampled_times):
    num_freqs = len(frequencies)
    ft_result_real = np.zeros(num_freqs)
    ft_result_imag = np.zeros(num_freqs)
    #dt = sampled_times[1] - sampled_times[0]  # Time interval between samples

    for i, freq in enumerate(frequencies):
        real_integrand = signal * np.cos(2 * np.pi * freq * sampled_times)
        ft_result_real[i] = np.trapz(real_integrand, sampled_times)
        
        imag_integrand = (-signal * np.sin(2 * np.pi * freq * sampled_times))  
        ft_result_imag[i] = np.trapz(imag_integrand, sampled_times)

    return ft_result_real, ft_result_imag

# Inverse Fourier Transform Function
def inverse_fourier_transform(ft_signal, frequencies, sampled_times):
    ft_real, ft_imag = ft_signal
    n = len(sampled_times)
    reconstructed_signal = np.zeros(n)
    df = frequencies[1] - frequencies[0]  # Frequency interval

    for i, t in enumerate(sampled_times):
        real_part = ft_real * np.cos(2 * np.pi * frequencies * t)
        imag_part = ft_imag * np.sin(2 * np.pi * frequencies * t)
        integrand = real_part - imag_part
        reconstructed_signal[i] = np.trapz(integrand, dx=df)

    return np.real(reconstructed_signal)

# Frequency ranges for experimentation
frequency_ranges = [(-1, 1), (-2, 2), (-5, 5)]

for func_name, y_values in functions.items():
    print(f"Processing {func_name} Function...")
    
    # Plot Original Function
    plt.figure(figsize=(12, 4))
    plt.plot(x_values, y_values, label=f"{func_name} Function")
    plt.title(f"{func_name} Function")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    plt.grid(True)
    plt.show()

   
    for i, freq_range in enumerate(frequency_ranges, 1):
       
        frequencies = np.linspace(freq_range[0], freq_range[1], 500)
        ft_data = fourier_transform(y_values, frequencies, x_values)

        # Plot the frequency spectrum
        magnitude_spectrum = np.sqrt(ft_data[0]**2 + ft_data[1]**2)
        plt.figure(figsize=(12, 6))
        plt.plot(frequencies, magnitude_spectrum, color="blue")
        plt.title(f"Frequency Spectrum of {func_name} (Range: {freq_range[0]} to {freq_range[1]})")
        plt.xlabel("Frequency (Hz)")
        plt.ylabel("Magnitude")
        plt.grid(True)
        plt.show()

     
        reconstructed_y_values = inverse_fourier_transform(ft_data, frequencies, x_values)

        # Plot Original vs Reconstructed Signals
        plt.figure(figsize=(12, 6))
        plt.plot(x_values, y_values, label=f"Original {func_name} Function", color="blue")
        plt.plot(x_values, reconstructed_y_values, label=f"Reconstructed (Range: {freq_range[0]} to {freq_range[1]})", color="red", linestyle="--")
        plt.title(f"Original vs Reconstructed {func_name} (Range: {freq_range[0]} to {freq_range[1]})")
        plt.xlabel("x")
        plt.ylabel("y")
        plt.legend()
        plt.grid(True)
        plt.show()
