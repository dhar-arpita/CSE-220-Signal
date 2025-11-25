import numpy as np
import matplotlib.pyplot as plt

class FourierSeries:
    def __init__(self, func, L, terms=10):
        self.func =  func
        self.L = L
        self.terms = terms
    

    def calculate_a0(self, N=1000):

        a = -self.L
        b = self.L
        dx = (b - a) / N

        x = np.linspace(a,b,N+1)
        y = self.func(x)

        A = np.trapezoid(y,x,dx)
        a0 = (1/(2*self.L)) * A
        
        return a0
        

    def calculate_an(self, n, N=1000):
       
        a = -self.L
        b = self.L
        dx = (b - a) / N

        x = np.linspace(a,b,N+1)
        f_x = self.func(x)

        cos_func = np.cos((n*np.pi*x)/self.L)
        y = f_x*cos_func

        A = np.trapezoid(y,x,dx)

        an = (1/self.L)*A
        return an
        

    def calculate_bn(self, n, N=1000):

        a = -self.L
        b = self.L
        dx = (b - a) / N

        x = np.linspace(a,b,N+1)
        f_x = self.func(x)

        sin_func = np.sin((n*np.pi*x)/self.L)
        y = f_x*sin_func

        A = np.trapezoid(y,x,dx)

        bn = (1/self.L)*A
        return bn

        

    def approximate(self, x):
       
        approx = np.full_like(x, self.calculate_a0()) 
    
    
        for n in range(1, self.terms + 1):
         an = self.calculate_an(n) 
         bn = self.calculate_bn(n)  
         approx += an * np.cos(n * np.pi * x / self.L) + bn * np.sin(n * np.pi * x / self.L)

        return approx


        




    def plot(self):
     
        x = np.linspace(-self.L , self.L , 1000) 
        original = self.func(x)  
        approximation = self.approximate(x)    

        
        plt.figure(figsize=(10, 6))
        plt.plot(x, original, label="Original Function", color="blue")
        plt.plot(x, approximation, label=f"Fourier Series Approximation (N={self.terms})", color="red", linestyle="--")
        plt.xlabel("x")
        plt.ylabel("f(x)")
        plt.legend()
        plt.title("Fourier Series Approximation")
        plt.grid(True)
        plt.show()


def target_function(x, function_type="square"):
  
    if function_type == "square":
        return np.sign(np.sin(x))  
        
    
    elif function_type == "sawtooth":
        return 2 * (x / np.pi - np.floor(x / np.pi + 0.5))
        
    
    elif function_type == "triangle":
        return 2 * np.abs(2 * (x / np.pi - np.floor(x / np.pi + 0.5))) - 1
        
    
    elif function_type == "sine":
        return np.sin(x)

    
    
    elif function_type == "cosine":
        return np.cos(x)

        
    
    else:
        raise ValueError("Invalid function_type. Choose from 'square', 'sawtooth', 'triangle', 'sine', or 'cosine'.")


if __name__ == "__main__":
    L = np.pi 
    terms = 10  

    
    for function_type in ["square", "sawtooth", "triangle", "sine", "cosine"]:
        print(f"Plotting Fourier series for {function_type} wave:")
        
        
        fourier_series = FourierSeries(lambda x: target_function(x, function_type=function_type), L, terms)
        fourier_series.plot()
