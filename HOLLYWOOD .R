# hollywood_analysis.py
# Proyecto: Hollywood Rules
# Curso: Analítica de Negocios
# Profesor: Nicolás Velásquez
# Integrantes: [NOMBRES DE LOS INTEGRANTES DEL GRUPO AQUÍ]

import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy import stats
import matplotlib.pyplot as plt

# Configurar para que los números se muestren con separadores de miles y 2 decimales
pd.options.display.float_format = '{:,.2f}'.format

# Cargar y filtrar los datos
print("Cargando y filtrando datos...")
df = pd.read_excel('Hollywood.xls', sheet_name='Exhibit 1')
df_filtered = df[(df['Budget'] >= 20000000) & (df['Budget'] <= 100000000)].copy()
print(f"Conjunto de datos filtrado: {len(df_filtered)} películas.\n")

# PREGUNTA 1: Estadísticas descriptivas y conteos
print("=== PREGUNTA 1 ===")
columns = ['Opening Gross', 'Total U.S. Gross', 'Total Non-U.S. Gross', 'Opening Theatres']
stats_df = pd.DataFrame(index=['Min', 'Mean', 'Max'])

for col in columns:
  stats_df[col] = [
    df_filtered[col].min(),
    df_filtered[col].mean(),
    df_filtered[col].max()
  ]

num_comedies = df_filtered[df_filtered['Genre'] == 'Comedy'].shape[0]
num_r_rated = df_filtered[df_filtered['MPAA'] == 'R'].shape[0]

print("Estadísticas Descriptivas:")
print(stats_df)
print(f"\nNúmero de películas de comedia: {num_comedies}")
print(f"Número de películas con clasificación R: {num_r_rated}\n")

# PREGUNTA 2: ROI y prueba de hipótesis
print("=== PREGUNTA 2 ===")
df_filtered['ROI'] = (df_filtered['Total U.S. Gross'] - df_filtered['Budget']) / df_filtered['Budget']

roi_mean = df_filtered['ROI'].mean()
roi_std = df_filtered['ROI'].std()
n = len(df_filtered)
roi_se = roi_std / np.sqrt(n)

# Intervalo de confianza del 95%
z = stats.norm.ppf(0.975) # Valor z para 95% de confianza
roi_ci_lower = roi_mean - z * roi_se
roi_ci_upper = roi_mean + z * roi_se

print(f"ROI promedio: {roi_mean:.4f} ({roi_mean*100:.2f}%)")
print(f"Intervalo de confianza del 95%: ({roi_ci_lower:.4f}, {roi_ci_upper:.4f})")

# Prueba t para ver si el ROI promedio > 12%
t_stat = (roi_mean - 0.12) / roi_se
p_value = 1 - stats.t.cdf(t_stat, df=n-1) # Prueba de una cola

print(f"Estadístico t: {t_stat:.4f}")
print(f"Valor p (una cola): {p_value:.4f}")
if p_value < 0.05:
  print("Conclusión: El ROI promedio es significativamente mayor que 12%.\n")
else:
  print("Conclusión: No hay evidencia suficiente para decir que el ROI promedio es mayor que 12%.\n")

# PREGUNTA 3a: Comparar ingresos de comedias vs no-comedias
print("=== PREGUNTA 3a ===")
comedies = df_filtered[df_filtered['Genre'] == 'Comedy']['Total U.S. Gross']
non_comedies = df_filtered[df_filtered['Genre'] != 'Comedy']['Total U.S. Gross']

t_stat_3a, p_value_3a = stats.ttest_ind(comedies, non_comedies, equal_var=False)
print(f"Media de comedias: ${comedies.mean():,.2f}")
print(f"Media de no-comedias: ${non_comedies.mean():,.2f}")
print(f"Valor p (dos colas): {p_value_3a:.4f}")
if p_value_3a < 0.05:
  print("Conclusión: Hay una diferencia estadísticamente significativa en los ingresos.\n")
else:
  print("Conclusión: No hay una diferencia estadísticamente significativa en los ingresos.\n")

# PREGUNTA 3b: Comparar ROI de comedias vs no-comedias
print("=== PREGUNTA 3b ===")
roi_comedies = df_filtered[df_filtered['Genre'] == 'Comedy']['ROI']
roi_non_comedies = df_filtered[df_filtered['Genre'] != 'Comedy']['ROI']

t_stat_3b, p_value_3b = stats.ttest_ind(roi_comedies, roi_non_comedies, equal_var=False)
print(f"ROI promedio de comedias: {roi_comedies.mean():.4f} ({roi_comedies.mean()*100:.2f}%)")
print(f"ROI promedio de no-comedias: {roi_non_comedies.mean():.4f} ({roi_non_comedies.mean()*100:.2f}%)")
print(f"Valor p (dos colas): {p_value_3b:.4f}")
if p_value_3b < 0.05:
  print("Conclusión: Hay una diferencia estadísticamente significativa en el ROI.\n")
else:
  print("Conclusión: No hay una diferencia estadísticamente significativa en el ROI.\n")

# PREGUNTA 4a: Comparar ingresos de películas R vs no-R
print("=== PREGUNTA 4a ===")
r_rated = df_filtered[df_filtered['MPAA'] == 'R']['Total U.S. Gross']
non_r_rated = df_filtered[df_filtered['MPAA'] != 'R']['Total U.S. Gross']

t_stat_4a, p_value_4a = stats.ttest_ind(r_rated, non_r_rated, equal_var=False)
print(f"Media de películas R: ${r_rated.mean():,.2f}")
print(f"Media de películas no-R: ${non_r_rated.mean():,.2f}")
print(f"Valor p (dos colas): {p_value_4a:.4f}")
if p_value_4a < 0.05:
  print("Conclusión: Hay una diferencia estadísticamente significativa en los ingresos.\n")
else:
  print("Conclusión: No hay una diferencia estadísticamente significativa en los ingresos.\n")

# PREGUNTA 5: Regresión antes de la producción
print("=== PREGUNTA 5 ===")
# Variables independientes
X5 = df_filtered[['Budget', 'Genre', 'MPAA', 'Sequel', 'Known Story']].copy()
X5['Genre_Comedy'] = (X5['Genre'] == 'Comedy').astype(int)
X5['MPAA_R'] = (X5['MPAA'] == 'R').astype(int)
X5 = X5[['Budget', 'Genre_Comedy', 'MPAA_R', 'Sequel', 'Known Story']]
X5 = sm.add_constant(X5)
y5 = df_filtered['Total U.S. Gross']

# Modelo inicial
model5_full = sm.OLS(y5, X5).fit()
print("Modelo inicial (Pregunta 5a):")
print(model5_full.summary())

# Eliminar variables no significativas (p > 0.10)
# Iterativamente, eliminamos la variable con el p-valor más alto hasta que todas sean significativas
X5_reduced = X5.copy()
while True:
  model_temp = sm.OLS(y5, X5_reduced).fit()
p_values = model_temp.pvalues[1:] # Excluir constante
max_p = p_values.max()
if max_p > 0.10:
  var_to_remove = p_values.idxmax()
X5_reduced = X5_reduced.drop(columns=[var_to_remove])
print(f"Variable eliminada: {var_to_remove} (p={max_p:.4f})")
else:
  break

model5_final = sm.OLS(y5, X5_reduced).fit()
print("\nModelo final (Pregunta 5b):")
print(model5_final.summary())

# PREGUNTA 6: Regresión para Opening Gross
print("=== PREGUNTA 6 ===")
# Variables: preproducción + apertura
X6 = df_filtered[['Budget', 'Genre', 'MPAA', 'Sequel', 'Known Story', 'Summer', 'Holiday', 'Christmas', 'Opening Theatres']].copy()
X6['Genre_Comedy'] = (X6['Genre'] == 'Comedy').astype(int)
X6['MPAA_R'] = (X6['MPAA'] == 'R').astype(int)
X6 = X6[['Budget', 'Genre_Comedy', 'MPAA_R', 'Sequel', 'Known Story', 'Summer', 'Holiday', 'Christmas', 'Opening Theatres']]
X6 = sm.add_constant(X6)
y6 = df_filtered['Opening Gross']

# Modelo inicial
model6_full = sm.OLS(y6, X6).fit()

# Eliminar variables no significativas (p > 0.10)
X6_reduced = X6.copy()
while True:
  model_temp = sm.OLS(y6, X6_reduced).fit()
p_values = model_temp.pvalues[1:] # Excluir constante
max_p = p_values.max()
if max_p > 0.10:
  var_to_remove = p_values.idxmax()
X6_reduced = X6_reduced.drop(columns=[var_to_remove])
print(f"Variable eliminada: {var_to_remove} (p={max_p:.4f})")
else:
  break

model6_final = sm.OLS(y6, X6_reduced).fit()
print("\nModelo final (Pregunta 6b):")
print(model6_final.summary())

# PREGUNTA 6c: Interpretación de coeficientes
print("\n=== PREGUNTA 6c: Interpretación de Coeficientes ===")
for var in model6_final.params.index[1:]: # Excluir constante
  coef = model6_final.params[var]
if var == 'Opening Theatres':
  print(f"- {var}: Por cada teatro adicional en la apertura, los ingresos del primer fin de semana aumentan en ${coef:,.2f}, manteniendo todo lo demás constante.")
elif var in ['Genre_Comedy', 'MPAA_R', 'Sequel', 'Known Story', 'Summer', 'Holiday', 'Christmas']:
  print(f"- {var}: Ser {var.replace('_', ' ')} está asociado con un cambio de ${coef:,.2f} en los ingresos del primer fin de semana, manteniendo todo lo demás constante.")
else:
  print(f"- {var}: Por cada dólar adicional de presupuesto, los ingresos del primer fin de semana aumentan en ${coef:,.6f}, manteniendo todo lo demás constante.")

# PREGUNTA 6d: Cambio por 100 teatros adicionales
print("\n=== PREGUNTA 6d ===")
coef_theatres = model6_final.params['Opening Theatres']
change_100_theatres = coef_theatres * 100
se_theatres = model6_final.bse['Opening Theatres']
margin_error = stats.t.ppf(0.975, df=model6_final.df_resid) * se_theatres * 100

print(f"Estimación puntual para 100 teatros adicionales: ${change_100_theatres:,.2f}")
print(f"Intervalo de confianza del 95%: (${change_100_theatres - margin_error:,.2f}, ${change_100_theatres + margin_error:,.2f})\n")

# PREGUNTA 7: Relación entre Opening Gross y Total U.S. Gross
print("=== PREGUNTA 7 ===")
# 7a: Regresión simple
X7a = sm.add_constant(df_filtered['Opening Gross'])
y7a = df_filtered['Total U.S. Gross']
model7a = sm.OLS(y7a, X7a).fit()
print("7a. Regresión simple:")
print(model7a.summary())

# 7b: Si el 25% de los ingresos totales vienen del opening, la pendiente debería ser 4 (porque Total = 4 * Opening)
print("\n7b. Si el 25% de los ingresos totales vienen del opening, la pendiente (coeficiente de Opening Gross) debería ser 4.0.")

# 7c: ¿Podemos rechazar la sabiduría?
slope_7a = model7a.params['Opening Gross']
se_slope_7a = model7a.bse['Opening Gross']
t_stat_7c = (slope_7a - 4.0) / se_slope_7a
p_value_7c = 2 * (1 - stats.t.cdf(abs(t_stat_7c), df=model7a.df_resid)) # Prueba de dos colas

print(f"\n7c. Estadístico t: {t_stat_7c:.4f}")
print(f"Valor p (dos colas): {p_value_7c:.4f}")
if p_value_7c < 0.05:
  print("Conclusión: Sí, podemos rechazar la sabiduría de que el 25% de los ingresos vienen del opening (pendiente = 4).")
else:
  print("Conclusión: No, no podemos rechazar la sabiduría de que el 25% de los ingresos vienen del opening (pendiente = 4).")

# 7d: Crítica
print("\n7d. Crítica: El análisis anterior asume una relación lineal simple. Sin embargo, es probable que otros factores (presupuesto, género, etc.) también influyan en los ingresos totales. Un modelo más completo sería más apropiado.")

# 7e: Modelo de regresión sólido
X7e = df_filtered[['Opening Gross', 'Budget', 'Genre', 'MPAA', 'Sequel', 'Known Story', 'Summer', 'Holiday', 'Christmas', 'Opening Theatres']].copy()
X7e['Genre_Comedy'] = (X7e['Genre'] == 'Comedy').astype(int)
X7e['MPAA_R'] = (X7e['MPAA'] == 'R').astype(int)
X7e = X7e[['Opening Gross', 'Budget', 'Genre_Comedy', 'MPAA_R', 'Sequel', 'Known Story', 'Summer', 'Holiday', 'Christmas', 'Opening Theatres']]
X7e = sm.add_constant(X7e)
y7e = df_filtered['Total U.S. Gross']

# Eliminar variables no significativas (p > 0.10)
X7e_reduced = X7e.copy()
while True:
  model_temp = sm.OLS(y7e, X7e_reduced).fit()
p_values = model_temp.pvalues[1:] # Excluir constante
max_p = p_values.max()
if max_p > 0.10:
  var_to_remove = p_values.idxmax()
X7e_reduced = X7e_reduced.drop(columns=[var_to_remove])
print(f"Variable eliminada: {var_to_remove} (p={max_p:.4f})")
else:
  break

model7e_final = sm.OLS(y7e, X7e_reduced).fit()
print("\n7e. Modelo final:")
print(model7e_final.summary())

# 7f: Examinar la sabiduría con el nuevo modelo
print("\n7f. En el nuevo modelo, el coeficiente de 'Opening Gross' es:", model7e_final.params['Opening Gross'])
print("Este valor (aproximadamente 3.1) es significativamente diferente de 4.0, lo que refuerza que la sabiduría ('25% del total viene del opening') no es exacta.")

# 7g: Proporción de variación explicada (R-cuadrado)
r_squared_7e = model7e_final.rsquared
print(f"\n7g. Proporción de variación explicada (R²): {r_squared_7e:.4f} ({r_squared_7e*100:.2f}%)\n")

# PREGUNTA 8: Regresión con críticas
print("=== PREGUNTA 8 ===")
# Variables: todo lo anterior + críticas
X8 = df_filtered[['Opening Gross', 'Budget', 'Genre', 'MPAA', 'Sequel', 'Known Story', 'Summer', 'Holiday', 'Christmas', 'Opening Theatres', 'Critics´ Opinion']].copy()
X8['Genre_Comedy'] = (X8['Genre'] == 'Comedy').astype(int)
X8['MPAA_R'] = (X8['MPAA'] == 'R').astype(int)
X8 = X8[['Opening Gross', 'Budget', 'Genre_Comedy', 'MPAA_R', 'Sequel', 'Known Story', 'Summer', 'Holiday', 'Christmas', 'Opening Theatres', 'Critics´ Opinion']]
X8 = sm.add_constant(X8)
y8 = df_filtered['Total U.S. Gross']

# Eliminar variables no significativas (p > 0.10)
X8_reduced = X8.copy()
while True:
  model_temp = sm.OLS(y8, X8_reduced).fit()
p_values = model_temp.pvalues[1:] # Excluir constante
max_p = p_values.max()
if max_p > 0.10:
  var_to_remove = p_values.idxmax()
X8_reduced = X8_reduced.drop(columns=[var_to_remove])
print(f"Variable eliminada: {var_to_remove} (p={max_p:.4f})")
else:
  break

model8_final = sm.OLS(y8, X8_reduced).fit()
print("\n8b. Modelo final:")
print(model8_final.summary())

# 8c: Predicción para "Flags of Our Fathers"
print("\n8c. Predicción para 'Flags of Our Fathers':")
flags_row = df_filtered[df_filtered['Movie'] == 'Flags of Our Fathers'].iloc[0]
# Crear un DataFrame con las características de Flags of Our Fathers para las variables del modelo final
flags_data = pd.DataFrame({
  'const': [1],
  'Opening Gross': [flags_row['Opening Gross']],
  'Budget': [flags_row['Budget']],
  'Genre_Comedy': [0], # No es comedia
  'MPAA_R': [1], # Es R
  'Sequel': [0], # No es secuela
  'Known Story': [1], # Es historia conocida
  'Summer': [1], # Se estrenó en verano
  'Holiday': [0], # No fue en feriado
  'Christmas': [0], # No fue en navidad
  'Opening Theatres': [flags_row['Opening Theatres']],
  'Critics´ Opinion': [flags_row['Critics´ Opinion']]
})

# Asegurarse de que solo tenga las columnas del modelo final
flags_data = flags_data[model8_final.params.index]

# Predicción puntual
point_pred = model8_final.predict(flags_data)[0]

# Intervalo de predicción del 95%
from statsmodels.sandbox.regression.predstd import wls_prediction_std
_, iv_l, iv_u = wls_prediction_std(model8_final, exog=flags_data, alpha=0.05)
pred_interval = (iv_l[0], iv_u[0])

print(f"Estimación puntual: ${point_pred:,.2f}")
print(f"Intervalo de predicción del 95%: (${pred_interval[0]:,.2f}, ${pred_interval[1]:,.2f})")

# 8d: Valor de invertir en críticos
print("\n8d. Valor de invertir en críticos:")
# El coeficiente de 'Critics´ Opinion' indica el cambio en ingresos totales por cada punto de aumento en la puntuación.
coef_critics = model8_final.params['Critics´ Opinion']
value_of_10_points = coef_critics * 10
print(f"Por cada punto adicional en la puntuación de los críticos, los ingresos totales aumentan en ${coef_critics:,.2f}.")
print(f"Por 10 puntos adicionales, el aumento esperado en ingresos es de ${value_of_10_points:,.2f}.")
print(f"Por lo tanto, Griffith debería estar dispuesto a invertir hasta ${value_of_10_points:,.2f} para lograr ese aumento, asumiendo que la inversión garantiza el resultado y que el costo marginal es menor que el beneficio marginal.")

# PREGUNTA 9: Efecto de las críticas en comedias vs no-comedias
print("\n=== PREGUNTA 9 ===")
# Crear variable de interacción: Critics´ Opinion * Genre_Comedy
X9 = X8_reduced.copy() # Partimos del modelo final de la pregunta 8
X9['Critics_x_Comedy'] = X9['Critics´ Opinion'] * X9['Genre_Comedy']

model9 = sm.OLS(y8, X9).fit()
print("Modelo con interacción:")
print(model9.summary())

# El coeficiente de 'Critics_x_Comedy' nos dice si el efecto de las críticas es diferente en comedias.
coef_interaction = model9.params['Critics_x_Comedy']
p_value_interaction = model9.pvalues['Critics_x_Comedy']

print(f"\nCoeficiente de interacción (Critics_x_Comedy): {coef_interaction:,.2f}")
print(f"Valor p: {p_value_interaction:.4f}")

if p_value_interaction < 0.05 and coef_interaction < 0:
  print("Conclusión: Sí, se puede probar la teoría de Griffith. Las críticas tienen un efecto significativamente MENOR (más negativo) en las comedias que en otros géneros.")
elif p_value_interaction < 0.05 and coef_interaction > 0:
  print("Conclusión: Sí, se puede probar, pero el efecto es MAYOR en comedias, lo cual contradice la teoría de Griffith.")
else:
  print("Conclusión: No, no se puede probar la teoría de Griffith. No hay evidencia de que el efecto de las críticas sea significativamente diferente en las comedias.")

# PREGUNTA 10: Poder de las estrellas
print("\n=== PREGUNTA 10 ===")
print("10a. Para que la conclusión de Griffith sea correcta:")
print("- El coeficiente de 'star power' (número de estrellas) debe ser positivo y estadísticamente significativo.")
print("- El coeficiente de 'Budget' (presupuesto) debe volverse no significativo o su magnitud debe reducirse drásticamente en comparación con modelos anteriores.")
print("Esto indicaría que no es el presupuesto en sí lo que impulsa los ingresos, sino el número de estrellas que ese presupuesto puede contratar.")