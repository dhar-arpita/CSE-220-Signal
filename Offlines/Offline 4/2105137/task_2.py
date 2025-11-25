import numpy as np
import matplotlib.pyplot as plt  
import time

def generate_signal(n):
    signal = np.random.rand(n)
    return signal

# DFT calculation
def dft(signal):
    N = len(signal)
    dft_result = np.zeros(N, dtype=complex)
    for k in range(N):
        for n in range(N):
            dft_result[k] += signal[n]*np.exp(-2j*np.pi*k*n/N)
    return dft_result

# IDFT calculation
def idft(spectrum):
    N = len(spectrum)
    idft_result = np.zeros(N, dtype=complex)
    for n in range(N):
        for k in range(N):
            idft_result[n] += spectrum[k] * np.exp(2j * np.pi * k * n / N)
    idft_result[n] /= N
    return idft_result
    

# fft calculation
def fft(a):
    a = np.array(a, dtype=complex) 
    n = len(a)

    if n <= 1:
        return a
   
    even_a = a[0::2]
    odd_a = a[1::2]
    even = fft(even_a)
    odd = fft(odd_a)


    Y = np.zeros(n, dtype=complex)
    middle = n // 2
    for k in range(middle):
        w = np.exp(-2j*np.pi*k/n)
        Y[k] = even[k] + w*odd[k]
        Y[k+middle] = even[k]-w*odd[k]
    return Y

# ifft calculation
def ifft(a):
    a = np.array(a, dtype=complex)  
    n = len(a)

    if n <= 1:
        return a

    
    even_a = a[0::2]
    odd_a = a[1::2]
    even = ifft(even_a)
    odd = ifft(odd_a)
   

    Y = np.zeros(n, dtype=complex)
    middle = n // 2
    for k in range(middle):
        w = np.exp(2j*np.pi*k/n)
        Y[k] = even[k] + w* odd[k]
        Y[k+middle] = even[k] - w*odd[k]
    return Y/n


# plot runtimes
def plot():
    sizes = [2 ** k for k in range(2, 10)] 
    dft_times, fft_times, idft_times, ifft_times = [], [], [], []

    for n in sizes:
        signal = generate_signal(n)

      
        dft_time = 0
        for _ in range(10):  
            start = time.time()
            dft(signal)
            dft_time += time.time() - start
        dft_times.append(np.mean(dft_time))  

      
        fft_time = 0
        for _ in range(10):
            start = time.time()
            fft(signal)
            fft_time += time.time() - start
        fft_times.append(np.mean(fft_time))

       
    
        idft_time = 0
        for _ in range(10):
            start = time.time()
            idft(signal)
            idft_time += time.time() - start
        idft_times.append(np.mean(idft_time))

  
        #freq = fft(signal)  
        ifft_time = 0
        for _ in range(10):
            start = time.time()
            ifft(signal)
            ifft_time += time.time() - start
        ifft_times.append(np.mean(ifft_time))


    plt.figure(figsize=(12,6))
    plt.plot(sizes,dft_times,label="DFT")
    plt.plot(sizes,fft_times,label="FFT")
    plt.xlabel("Input Size(n)")
    plt.ylabel("Runtime (seconds)")
    plt.title("DFT vs FFT Runtime Comparison")
    plt.legend()
    plt.show()


    plt.figure(figsize=(12,6))
    plt.plot(sizes,dft_times,label="IDFT")
    plt.plot(sizes,fft_times,label="IFFT")
    plt.xlabel("Input Size(n)")
    plt.ylabel("Runtime (seconds)")
    plt.title("IDFT vs IFFT Runtime Comparison")
    plt.legend()
    plt.show()



if __name__ == '__main__':

    plot()    
