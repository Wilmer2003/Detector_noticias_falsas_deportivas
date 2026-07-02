#Imprtacion de librerias

import pandas as pd
import numpy as np
import seaborn as sns
import re
import string
import time
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import cross_val_score

#Recoleccion de datos

###Proceso de adquiscion de datos

from google.colab import drive
drive.mount('/content/drive')

# Configuración visual para gráficos
sns.set_theme(style="whitegrid")
print("Cargando los datasets...")
PATH = '/content/drive/MyDrive/PROYECTO- Clasificacion de noticias/'

# Carga de datasets
gossipcop_real = pd.read_csv(PATH + 'gossipcop_real.csv', sep=';', encoding='latin1')
gossipcop_fake = pd.read_csv(PATH + 'gossipcop_fake.csv', sep=';', encoding='latin1')

# Etiquetado de clases
gossipcop_real['label'] = 1
gossipcop_fake['label'] = 0

# Unión y limpieza de datos
print("Uniendo y limpiando datos...")

# Combinar datasets
df = pd.concat([gossipcop_real, gossipcop_fake], ignore_index=True)

# Eliminar registros vacíos en la columna title
df = df.dropna(subset=['title'])

# Información general del dataset
print("\nDatasets cargados y unidos correctamente\n")

print(f"▸ gossipcop_real.csv : {gossipcop_real.shape[0]:>6} filas × {gossipcop_real.shape[1]} columnas")
print(f"▸ gossipcop_fake.csv : {gossipcop_fake.shape[0]:>6} filas × {gossipcop_fake.shape[1]} columnas")
print(f"▸ Dataset combinado  : {df.shape[0]:>6} filas × {df.shape[1]} columnas")

print("\nColumnas y tipos de dato:")
print(df.dtypes.rename('tipo'))
print("\nPrimeras 3 filas del dataset combinado:")
display(df.head(3))


###Exploración de datos y hallazgos

print("\n INICIANDO EXPLORACIÓN DE DATOS (EDA)\n")
# 3.3.1 Valores nulos y duplicados

print(" VALORES NULOS POR COLUMNA")
print(df.isnull().sum().to_string())
print(f"\n REGISTROS DUPLICADOS: {df.duplicated().sum()}")

# 3.3.2 Distribución de clases

conteo = df['label'].value_counts().rename({1:'Real', 0:'Fake'})
pct = conteo / conteo.sum() * 100

print(f"\n DISTRIBUCIÓN DE CLASES")
print(f"  ▸ Noticias Reales : {conteo['Real']:>6} ({pct['Real']:.1f}%)")
print(f"  ▸ Noticias Falsas : {conteo['Fake']:>6} ({pct['Fake']:.1f}%)")

# Gráfico de distribución de clases

fig, ax = plt.subplots(figsize=(6, 4))
colores = ['#2ecc71', '#e74c3c']

barras = ax.bar( ['Real', 'Fake'], [conteo['Real'], conteo['Fake']],
    color=colores, edgecolor='black', width=0.5 )

for barra in barras:
    ax.text(
        barra.get_x() + barra.get_width()/2, barra.get_height() + 150,
        f'{barra.get_height():,}', ha='center', fontsize=11, fontweight='bold' )

ax.set_title('Distribución de clases en el dataset', fontsize=13)
ax.set_ylabel('Cantidad de noticias')

plt.tight_layout()
plt.show()

# ═══════════════════════════════════════════════════════════
# 3.3.3 Análisis de longitud de títulos
# ═══════════════════════════════════════════════════════════

print("\n ANALIZANDO LONGITUD DE LOS TÍTULOS...")
# Crear nueva columna con cantidad de palabras
df['word_count'] = df['title'].apply(lambda x: len(str(x).split()))

# Histograma
plt.figure(figsize=(10, 5))
sns.histplot( data=df, x='word_count', hue='label', bins=30, kde=True, palette='viridis', alpha=0.6 )

plt.title('Distribución de palabras por título')
plt.xlabel('Cantidad de palabras')
plt.ylabel('Frecuencia')

plt.tight_layout()
plt.show()

# ═══════════════════════════════════════════════════════════
# 3.3.4 Detección de outliers
# ═══════════════════════════════════════════════════════════

plt.figure(figsize=(8, 5))
sns.boxplot( data=df, x='label', y='word_count', palette='viridis')

plt.title('Dispersión de palabras por clase')
plt.xlabel('Clase (0 = Fake | 1 = Real)')
plt.ylabel('Cantidad de palabras')

plt.tight_layout()
plt.show()



###Hallazgos iniciales

print("\n HALLAZGOS INICIALES DEL EDA\n")
print(f" Total de registros válidos: {len(df):,}")
print("\n Proporción de clases:")
print(df['label'].value_counts(normalize=True)
      .rename({1:'Real', 0:'Fake'})
      .apply(lambda x: f"{x*100:.2f}%")
      .to_string())

print("\n📝 Promedio de palabras por título:")
print(f"  ▸ Noticias Reales : {df[df['label']==1]['word_count'].mean():.2f} palabras")
print(f"  ▸ Noticias Falsas : {df[df['label']==0]['word_count'].mean():.2f} palabras")
print("\n✅ Exploración de datos completada correctamente.")


#PUNTO 4: PREPARACIÓN DE DATOS PARA EL MODELO

gossipcop_real = gossipcop_real.drop(columns=['Unnamed: 4', 'Unnamed: 5'], errors='ignore')
gossipcop_fake = gossipcop_fake.drop(columns=['Unnamed: 4', 'Unnamed: 5'], errors='ignore')

print(real.head())
print(fake.head())

print(real.shape)
print(fake.shape)

real = gossipcop_real.drop(columns=['Unnamed: 4', 'Unnamed: 5'], errors='ignore')
fake = gossipcop_fake.drop(columns=['Unnamed: 4', 'Unnamed: 5'], errors='ignore')

real['tipo_noticia'] = 1
fake['tipo_noticia'] = 0

df = pd.concat([real, fake], ignore_index=True)

df = df.dropna(subset=['title'])

df = df.drop_duplicates(subset=['title'])


def limpiar_texto(texto):

    texto = texto.lower()

    texto = re.sub(r'http\\S+', '', texto)

    texto = re.sub(r'\\d+', '', texto)

    texto = texto.translate(
        str.maketrans('', '', string.punctuation)
    )

    texto = re.sub(r'\\s+', ' ', texto).strip()

    return texto

##Aplicacion de la normalizacion 

df['title_clean'] = df['title'].apply(limpiar_texto)


df['longitud_titulo'] = df['title_clean'].apply(len)

df['cantidad_palabras'] = df['title_clean'].apply(
    lambda x: len(x.split())
)

df['mayusculas'] = df['title'].apply(
    lambda x: sum(1 for c in str(x) if c.isupper())
)

df['exclamaciones'] = df['title'].apply(
    lambda x: x.count('!')
)


vectorizer = TfidfVectorizer(
    stop_words='english',
    max_features=5000
)

X = vectorizer.fit_transform(df['title_clean'])

y = df['tipo_noticia']

##Particion del conjunto de datos 

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


##Verificacion final

print(X_train.shape)
print(X_test.shape)

print(y_train.value_counts())
print(y_test.value_counts())


##Guardando el normalizado 

def save_dataframe_to_csv(dataframe, filename='Data_limpio.csv', index=False):

    dataframe.to_csv(filename, index=index)
    print(f"Guardado correctamente{filename}")

save_dataframe_to_csv(df, 'normalizado.csv')


#Punto 5: Selecciòn del modelo

##Definicion del grid de hiperparametros
rf = RandomForestClassifier(random_state=42, class_weight='balanced')

param_grid = {
    'n_estimators': [200, 300],
    'max_depth': [None, 20, 30],
    'min_samples_split': [5, 10],
    'criterion': ['gini', 'entropy']
}

##Confiugracion de la validacion cruzada y busqueda de hiperparametros

cv_strat = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=cv_strat,
    n_jobs=-1,
    scoring='precision',
    verbose=2
)
print("Entrenando con GridSearchCV. Esto puede tomar varios minutos...")
start_time = time.time()

##Ajuste del modelo

grid_search.fit(X_train, y_train)
end_time = time.time()
print(f"Búsqueda finalizada en {(end_time - start_time) / 60:.2f} minutos.")


##Resultados y extraccion del mejor modelo

print("\n--- Resultados de la Búsqueda ---")
print(f"Mejores parámetros optimizados: {grid_search.best_params_}")
print(f"Mejor precisión obtenida: {grid_search.best_score_:.4f}")
best_rf_model = grid_search.best_estimator_


##Prediccion con el dataset de prueba usanndo el mejor modelo

predict = best_rf_model.predict(X_test)



#Entrenammiento del modelo 

model = RandomForestClassifier()

##Validacion cruzada para evaluar el modelo

scores = cross_val_score(
    model,
    X,
    y,
    cv=5,
    scoring='accuracy'
)

print(scores.mean())

##Optimizacion de hiperparametros y validacion cruzada

param_grid = {
    'n_estimators': [200, 300],
    'max_depth': [None, 20, 30],
    'min_samples_split': [5, 10],
    'criterion': ['gini', 'entropy'],
    'class_weight': ['balanced']
}

grid_search = GridSearchCV(
    estimator=RandomForestClassifier(random_state=42),
    param_grid=param_grid,
    cv=3,
    n_jobs=-1,
    scoring='precision',
    verbose=1
)

grid_search.fit(X_train, y_train)

print(f"Mejores parámetros optimizados: {grid_search.best_params_}")
print(f"Mejor precisión obtenida: {grid_search.best_score_:.4f}")

##Entrenamiento de random forest 


model = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_split=10,
    criterion='gini',
    class_weight='balanced',
    random_state=42
)


model.fit(X_train, y_train)


##prediccion con el dataset de prueba usando el modelo entrenado

predict = model.predict(X_test)