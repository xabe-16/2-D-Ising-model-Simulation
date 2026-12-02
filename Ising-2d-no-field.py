import numpy as np
import matplotlib.pyplot as plt
import time # To time simulation runtime 
from numba import njit # To Speed up simulation runtime
from scipy.optimize import curve_fit # Built in function for curve fitting

## N = Number of spins along one axis
## it = Iteration number for given temperature
## B = Magnetic field
## temp_lower_limit = start = starting temperature
## temp_upper_limit = stop = final temperature
## temp_steps = steps = Number of temperature points
## n = Current temperature simulation number
## prev_grid = Resulting grid of last temperature run
## result_grid = same as prev_grid
## beta = 1 / temperature
## index_x = x index of flipped spin
## index_y = y index of flipped spin
## s = grid that is running through current iteration
## a = regression amplitude coefficient
## b = regression exponent coefficient
## T_c = Curie temperature
## T_c_index = Curie temperature index
## reduced_temp = abs(T - T_c) / T_c
## tt = Temperatures up to index of T_c
## mm = magnetizations up to index of T_c

## Initializes variables and runs simulations for different temperatures and returns given magnetization
@njit
def magnetization_and_temperature_values(N, it, B, temp_lower_limit, temp_upper_limit, temp_steps):
  temperatures = np.linspace(temp_lower_limit, temp_upper_limit, temp_steps)
  magnetizations = np.zeros(temp_steps)
  prev_grid = np.zeros((N, N), dtype = np.int8)
  for i in range(temp_steps):
    print(i)
    t = temperatures[i]
    magnetizations[i], prev_grid = temperature_run(t, N, it, B, temp_steps, i, prev_grid)
  return magnetizations, temperatures

## Returns magnetization and spin grid
@njit
def temperature_run(t, N, it, B, temp_steps, n, prev_grid):
  magnetization = 0
  beta = 1 / t
  result_grid = monte_carlo_run(beta, N, it, B, n, prev_grid)
  magnetization = magnetization + mag(result_grid, N)
  #plotter(starting_grid, result_grid, magnetization)
  return magnetization, result_grid

## Runs iterations of metropolis algorithm and returns ordered grid
@njit
def monte_carlo_run(beta, N, it, B, n, prev_grid):
  # Initilizes starting grid if it is first simulation  
  if n == 0:
      grid = cold_grid(N)
      current_grid = np.copy(grid)
  else:
      current_grid = np.copy(prev_grid)
      
  for i in range(it):
    current_grid = monte_carlo_it(current_grid, beta, N, B)
  return current_grid

## Returns grid of randomly orientated spins
@njit
def random_grid(N):
  s = np.ones((N, N), dtype= np.int8)
  for i in range(N):
    for j in range(N):
      rand = np.random.random()
      if rand > 0.5:
        s[i][j] = -s[i][j]
  return s

## Returns grid of all spins up
@njit
def cold_grid(N):
    s = np.ones((N, N), dtype= np.int8)
    return s

## Runs one monte carlo iteration and returns ordered grid
@njit
def monte_carlo_it(current_grid, beta, N, B):
  index_x, index_y = flip_index_func(N)
  current_E = energy(current_grid, index_x, index_y, N, B)
  trial_grid = trial_grid_func(current_grid, index_x, index_y)
  trial_E = energy(trial_grid, index_x, index_y, N, B)
  if trial_E < current_E:
    return current_grid
  else:
    rellative_prob = energy_diff(current_E, trial_E, beta)
    r = np.random.random()
    if rellative_prob > r:
      return current_grid
  return trial_grid_func(current_grid, index_x, index_y)

## Chooses indices where spin will be flipped and returns them
@njit
def flip_index_func(N):
  index_x = int(np.floor(N * np.random.random()))
  index_y = int(np.floor(N * np.random.random()))
  return index_x, index_y

## Calculates and returns energy of a randomly fliped spin system
@njit
def energy(s, index_x, index_y, N, B):
  i, j = index_x, index_y
  if corners(i, j, N):
    return corners_energy(i, j, s, N, B)
  elif sides(i, j, N):
    return sides_energy(i, j, s, N, B)
  else:
    E = -1 * s[i][j] * (s[i - 1][j] + s[i + 1][j] + s[i][j - 1] + s[i][j + 1]) - B * s[i][j]
    return E

# Returns True if fliped spin is at a corner
@njit
def corners(i, j, N):
  if i == 0:
    if j == 0 or j == N - 1:
      return True
  elif i == N - 1:
    if j == 0 or j == N - 1:
      return True
  return False

# Calculates and returns energy of fliped spin at corners
@njit
def corners_energy(i, j, s, N, B):
  if i == 0 and j == 0:
    E = -1 * s[i][j] * (s[i + 1][j] + s[i][j + 1] + s[N - 1][j] + s[i][N - 1]) - B * s[i][j]
    return E
  elif i == 0 and j == N - 1:
    E = -1 * s[i][j] * (s[i + 1][j] + s[i][j - 1] + s[N - 1][j] + s[i][0]) - B * s[i][j]
    return E
  elif i == N - 1 and j == 0:
    E = -1 * s[i][j] * (s[i - 1][j] + s[i][j + 1] + s[0][j] + s[i][N - 1]) - B * s[i][j]
    return E
  elif i == N - 1 and j == N - 1:
    E = -1 * s[i][j] * (s[i - 1][j] + s[i][j - 1] + s[0][j] + s[i][0]) - B * s[i][j]
  return E

# Returns True if fliped spin is at a side
@njit
def sides(i, j, N):
  if i == 0 or i == N - 1 or j == 0 or j == N - 1:
    return True
  return False

# Calculates energy of fliped spin at sides
@njit
def sides_energy(i, j, s, N, B):
  if i == 0:
    E = -1 * s[i][j] * (s[i + 1][j] + s[i][j - 1] + s[i][j + 1] + s[N - 1][j]) - B * s[i][j]
    return E
  elif i == N - 1:
    E = -1 * s[i][j] * (s[i - 1][j] + s[i][j + 1] + s[i][j - 1] + s[0][j]) - B * s[i][j]
    return E
  elif j == 0:
    E = -1 * s[i][j] * (s[i - 1][j] + s[i + 1][j] + s[i][j + 1] + s[i][N - 1]) - B * s[i][j]
    return E
  elif j == N - 1:
    E = -1 * s[i][j] * (s[i - 1][j] + s[i + 1][j] + s[i][j - 1] + s[i][0]) - B * s[i][j]
    return E

## Flips the spin on a given index
@njit
def trial_grid_func(s, index_x, index_y):
  s[index_x][index_y] = -s[index_x][index_y]
  return s

## Calculates and returns Relative probability of trial system with their energy difference
@njit
def energy_diff(current_E, trial_E, beta):
  return np.exp((current_E - trial_E) * beta)

## With given grid s, returns abs value of magnetization
@njit
def mag(result_grid, N):
  sum = 0
  mag_saturation = N * N
  for i in range(N):
    for j in range(N):
      sum = sum + result_grid[i][j]
  return np.abs(sum / mag_saturation)

## Plots grid of spins
def plotter(starting_grid, result_grid, magnetization):
  print("final magnetization is : ")
  print(magnetization)
  plt.imshow(result_grid, cmap = 'autumn')
  plt.title("result")
  plt.show()
  plt.imshow(starting_grid)
  plt.title("starting")

## Returns value of a function
def power_law(x, a, b):
    return a * x ** b

## Returns index of T_c
@njit
def index_finder(reduced_temp):
    for i in range(len(reduced_temp)):
        if reduced_temp[i] < 0:
            return i

## Returns best suited coeficients of function by minimizing error
@njit
def nonlinear_ls_fitting(x, y):
  N = len(x)
  runs = N ** 3
  a, b = 1.0, 0.125
  for i in range(runs):
    initial_error = error(a, b, x, y, N)
    temp_a = a + random_step()
    temp_b = b + random_step()
    trial_error = error(temp_a, temp_b, x, y, N)
    if trial_error < initial_error:
      a, b = temp_a, temp_b
  return a, b

## Returns error by summing distances from points to fited curve
@njit
def error(a, b, x, y, N):
  sum = 0.0
  for j in range(N):
    f = a * (x[j] ** b)
    sum = sum + np.square(y[j] - f)
  return sum

## Returns random number by which the fitting functions coefficients will change
@njit
def random_step():
  a = 1.0
  b = np.random.random() * 0.002
  if np.random.random() < 0.5:
    a = -1.0
  return a * b
        
start = 2.1
stop = 2.265
steps = 40
T_c = 2.269

## Initial run for numba to compile code quickly
#[m, temperatures] = magnetization_and_temperature_values(20, 1000, 0.0, 0.1, 5.1, 30)

start_time = time.time() # Starting timer
## Main run of simulation
[m, temperatures] = magnetization_and_temperature_values(256, 3 * int(1e8), 0.0, start, stop, steps)

reduced_temp = (-temperatures + T_c) / T_c
T_c_index = index_finder(reduced_temp)
tt = reduced_temp[:T_c_index]
mm = m[:T_c_index]

popt, pcov = curve_fit(power_law, tt, mm, p0 = [1.0, 0.2]) ## Built in regresion
a, b = nonlinear_ls_fitting(tt, mm) ## My regresion

print(f"My regression exponent coefficient - {b}")
print(f"My regression amplitude coefficient - {a}")
print(f"Built in regression exponent coefficient - {popt[1]}")
print(f"Built in regression amplitude coefficient - {popt[0]}")

## values of fitted function
y = power_law(tt, a, b)

plt.clf()
plt.plot(-tt, y, 'red')
plt.plot(-reduced_temp, m, 'o',color = 'blue', markersize = 2)
plt.xlabel("T(k)")
plt.ylabel("magnetization")
plt.grid()
print("Process finished --- %s seconds ---" % (time.time() - start_time))

plt.savefig("magnetization_fit.png", dpi=150)
plt.show()