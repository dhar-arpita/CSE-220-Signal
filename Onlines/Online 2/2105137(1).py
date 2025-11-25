import numpy as np
import matplotlib.pyplot as plt

#implement the necessary functions here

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


def cross_correlation(signal_a, signal_b):
    fft_a = fft(signal_a)
    fft_b = fft(signal_b)
    conjugate_b = np.conj(fft_b)
    product = fft_a * conjugate_b
    correlation = ifft(product)
    return correlation

# Find the lag
def find_lag(correlation):
                       
    lag = np.argmax(correlation)
    if lag <= len(correlation) // 2:
      return lag
    else:
      return lag - len(correlation)



image = plt.imread("D:\Online_C\image.png")
print(image)
shifted_image = plt.imread("D:\Online_C\shifted_image.png")
signal_a = fft(image[:,200])
signal_b = fft(shifted_image[:,200])
correlation = cross_correlation(signal_a,signal_b)
lag = find_lag(correlation)
print(lag)
plt.figure(figsize=(12, 8))

signal_c = fft(image[102,:])
signal_d = fft(shifted_image[102,:])
correlation2 = cross_correlation(signal_c,signal_d)
lag2 = find_lag(correlation)
print(lag2)
plt.figure(figsize=(12, 8))

# Original Image
plt.subplot(2, 3, 1)
plt.imshow(image, cmap='gray')
plt.title("Original Image")
plt.axis('off')

# Shifted Image
plt.subplot(2, 3, 2)
plt.imshow(shifted_image, cmap='gray')
plt.title(f"Shifted Image")
plt.axis('off')


# Reversed Shifted Image
#plt.subplot(2, 3, 3)
#plt.imshow(reversed_shifted_image, cmap='gray')
#plt.title("Reversed Shifted Image")
#plt.axis('off')

plt.tight_layout()
plt.show()
