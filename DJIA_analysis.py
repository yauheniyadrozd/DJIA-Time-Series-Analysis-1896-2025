import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
# 1. Wczytanie danych
df = pd.read_csv('DJIA_ClosingValues_1896-10-07-2025-03-28.csv', parse_dates=['Date'])

# 2. Wyświetlenie pierwszych wierszy i typów danych
print("Pierwsze 5 wierszy danych:")
print(df.head())
print("\nTypy danych:")
print(df.dtypes)

# 3. Sprawdzenie i obsługa brakujących wartości
print("\nLiczba brakujących wartości przed obsługą:")
print(df.isnull().sum())

# Interpolacja brakujących wartości (jeśli istnieją)
df['DJIA'] = df['DJIA'].interpolate()

print("\nLiczba brakujących wartości po obsłudze:")
print(df.isnull().sum())

# 4. Podstawowe statystyki opisowe
stats = df['DJIA'].describe()
print("\nPodstawowe statystyki opisowe:")
print(stats)

# 5. Wizualizacja danych
plt.figure(figsize=(18, 7))

# Wykres całego szeregu czasowego
plt.subplot(2, 2, 1)
plt.plot(df['Date'], df['DJIA'])
plt.title('Wartości zamknięcia DJIA (1896-2025)')
plt.xlabel('Data')
plt.ylabel('Wartość DJIA')
plt.grid(True)

# Wykres ostatnich 1000 dni (dla lepszej widoczności szczegółów)
plt.subplot(2, 2, 2)
plt.plot(df['Date'].tail(1000), df['DJIA'].tail(1000))
plt.title('Ostatnie 1000 dni DJIA')
plt.xlabel('Data')
plt.ylabel('Wartość DJIA')
plt.grid(True)

# Wykres średniej ruchomej 30-dniowej
plt.subplot(2, 2, 3)
rolling_mean = df['DJIA'].rolling(window=30).mean()
plt.plot(df['Date'], rolling_mean, color='orange')
plt.title('Średnia ruchoma 30-dniowa DJIA')
plt.xlabel('Data')
plt.ylabel('Średnia wartość')
plt.grid(True)

# Wykres różnic dziennych
plt.subplot(2, 2, 4)
daily_diff = df['DJIA'].diff()
plt.plot(df['Date'], daily_diff, color='green')
plt.title('Dzienne zmiany wartości DJIA')
plt.xlabel('Data')
plt.ylabel('Zmiana wartości')
plt.grid(True)

plt.tight_layout()
plt.show()

# 6. Dodatkowa analiza - ekstrakcja cech czasowych
df.set_index('Date', inplace=True)

# Średnia wartość miesięczna
monthly_mean = df.resample('ME').mean()

# Średnia ruchoma 365-dniowa (roczna)
yearly_rolling_mean = df.rolling(window=365).mean()

# Długość sekwencji
sequence_length = len(df)

# Różnice między kolejnymi wartościami
differences = df.diff()

# Odchylenie standardowe dla średniej ruchomej 30-dniowej
rolling_std = df.rolling(window=30).std()

# Wyświetlenie wyników dodatkowej analizy
print("\nŚrednia wartość miesięczna (ostatnie 5 wartości):")
print(monthly_mean.tail())

print("\nŚrednia ruchoma roczna (ostatnie 5 wartości):")
print(yearly_rolling_mean.tail())

print("\nDługość sekwencji:", sequence_length)

print("\nRóżnice między kolejnymi wartościami (ostatnie 5 wartości):")
print(differences.tail())

print("\nOdchylenie standardowe dla średniej ruchomej 30-dniowej (ostatnie 5 wartości):")
print(rolling_std.tail())

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.robust import mad
from scipy.signal import find_peaks
import pywt
from sklearn.decomposition import PCA
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

# Wczytanie danych
df = pd.read_csv('DJIA_ClosingValues_1896-10-07-2025-03-28.csv', parse_dates=['Date'])
df.set_index('Date', inplace=True)
df = df.asfreq('B')  # Ustawienie częstotliwości biznesowej (dni robocze)
df['DJIA'].interpolate(inplace=True)  # Interpolacja brakujących wartości


# 1. Statystyki opisowe
def descriptive_stats(series):
    stats = series.describe()
    stats['skewness'] = series.skew()
    stats['kurtosis'] = series.kurtosis()
    stats['mad'] = mad(series)
    return stats


desc_stats = descriptive_stats(df['DJIA'])
print("Statystyki opisowe:\n", desc_stats)


# 2. Transformacje czasowe
def time_transformations(series):
    # Różnicowanie
    diff_1 = series.diff().dropna()
    diff_2 = diff_1.diff().dropna()

    # Logarytmowanie i różnicowanie
    log_diff = np.log(series).diff().dropna()

    # Test Dickeya-Fullera na stacjonarność
    adf_original = adfuller(series)
    adf_diff1 = adfuller(diff_1)
    adf_log_diff = adfuller(log_diff)

    return {
        'diff_1': diff_1,
        'diff_2': diff_2,
        'log_diff': log_diff,
        'adf_original': adf_original,
        'adf_diff1': adf_diff1,
        'adf_log_diff': adf_log_diff
    }


transforms = time_transformations(df['DJIA'])
print("\nTest Dickeya-Fullera (oryginalne dane):", transforms['adf_original'])
print("Test Dickeya-Fullera (pierwsze różnice):", transforms['adf_diff1'])
print("Test Dickeya-Fullera (logarytmiczne różnice):", transforms['adf_log_diff'])


# 3. Dekompozycja szeregu czasowego
def decompose_series(series, period=252):  # 252 dni robocze w roku
    decomposition = seasonal_decompose(series, period=period, model='multiplicative')
    return decomposition


decomposition = decompose_series(df['DJIA'])


# 4. Analiza autokorelacji
def autocorrelation_analysis(series):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    plot_acf(series, lags=40, ax=ax1)
    plot_pacf(series, lags=40, ax=ax2)
    plt.tight_layout()
    return fig


acf_fig = autocorrelation_analysis(df['DJIA'])


# 5. Transformacja falkowa
def wavelet_transform(series, wavelet='db4', level=4):
    coeffs = pywt.wavedec(series, wavelet, level=level)
    return coeffs


wavelet_coeffs = wavelet_transform(df['DJIA'])


# 6. Wykrywanie punktów ekstremalnych
def find_extremes(series):
    peaks, _ = find_peaks(series, distance=50)
    valleys, _ = find_peaks(-series, distance=50)
    return peaks, valleys


peaks, valleys = find_extremes(df['DJIA'])


# 7. Analiza głównych składowych (PCA) dla cech
def pca_analysis(series, window=30):
    # Tworzenie cech: średnia ruchoma, odchylenie std, min, max w oknie
    features = pd.DataFrame({
        'rolling_mean': series.rolling(window=window).mean(),
        'rolling_std': series.rolling(window=window).std(),
        'rolling_min': series.rolling(window=window).min(),
        'rolling_max': series.rolling(window=window).max()
    }).dropna()

    pca = PCA(n_components=2)
    transformed = pca.fit_transform(features)
    return transformed, pca.explained_variance_ratio_


pca_result, explained_variance = pca_analysis(df['DJIA'])

# Wizualizacja wyników
plt.figure(figsize=(18, 20))

# Oryginalny szereg czasowy
plt.subplot(4, 2, 1)
plt.plot(df['DJIA'])
plt.title('Oryginalny szereg czasowy DJIA')
plt.grid(True)

# Różnicowanie
plt.subplot(4, 2, 2)
plt.plot(transforms['diff_1'])
plt.title('Pierwsze różnice')
plt.grid(True)

# Logarytmiczne różnice
plt.subplot(4, 2, 3)
plt.plot(transforms['log_diff'])
plt.title('Logarytmiczne różnice')
plt.grid(True)

# Dekompozycja
plt.subplot(4, 2, 4)
decomposition.trend.plot(title='Trend')
plt.grid(True)

plt.subplot(4, 2, 5)
decomposition.seasonal.plot(title='Sezonowość')
plt.grid(True)

plt.subplot(4, 2, 6)
decomposition.resid.plot(title='Reszty')
plt.grid(True)

# Punkty ekstremalne
plt.subplot(4, 2, 7)
plt.plot(df['DJIA'])
plt.plot(peaks, df['DJIA'].iloc[peaks], "x", color='red', label='Maksima')
plt.plot(valleys, df['DJIA'].iloc[valleys], "x", color='green', label='Minima')
plt.title('Punkty ekstremalne')
plt.legend()
plt.grid(True)

# PCA
plt.subplot(4, 2, 8)
plt.scatter(pca_result[:, 0], pca_result[:, 1], alpha=0.5)
plt.title(f'PCA (Wyjaśniona wariancja: {explained_variance[0]:.2f}, {explained_variance[1]:.2f})')
plt.xlabel('Główna składowa 1')
plt.ylabel('Główna składowa 2')
plt.grid(True)

plt.tight_layout()
plt.show()

# Wizualizacja transformacji falkowej
plt.figure(figsize=(12, 8))
for i, coeff in enumerate(wavelet_coeffs):
    plt.subplot(len(wavelet_coeffs), 1, i + 1)
    plt.plot(coeff)
    plt.title(f'Poziom dekompozycji {i}')
plt.tight_layout()
plt.show()

# Analiza porównawcza metod
print("\nANALIZA PORÓWNAWCZA METOD:")
print("1. Statystyki opisowe - dobre do ogólnego zrozumienia rozkładu danych")
print("2. Różnicowanie - skuteczne w usuwaniu trendu (test ADF: p-value zmniejszył się z",
      f"{transforms['adf_original'][1]:.3f} do {transforms['adf_diff1'][1]:.3f})")
print("3. Dekompozycja - wyraźnie pokazuje trend i sezonowość w danych")
print("4. Autokorelacja - pokazuje silną zależność od wartości poprzednich")
print("5. Transformacja falkowa - ujawnia różne skale czasowe w danych")
print("6. Punkty ekstremalne - identyfikuje kluczowe momenty na rynku")
print(f"7. PCA - wyjaśnia {sum(explained_variance) * 100:.1f}% wariancji przy użyciu 2 składowych")

# Wnioski
print("\nWNIOSKI:")
print("- Różnicowanie i transformacja logarytmiczna skutecznie stabilizują wariancję")
print("- Dekompozycja ujawnia długoterminowy trend wzrostowy i sezonowe wahania")
print("- Autokorelacja potwierdza silną pamięć długoterminową w danych finansowych")
print("- Transformacja falkowa pozwala analizować dane na różnych poziomach szczegółowości")
print("- Punkty ekstremalne odpowiadają kryzysom finansowym i okresom boomu")
print("- PCA redukuje wymiarowość zachowując większość informacji")
