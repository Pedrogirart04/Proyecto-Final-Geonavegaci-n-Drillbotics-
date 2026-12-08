"""
buscar_arquitectura_v2.py — Segunda vuelta de la búsqueda de arquitectura
para Fase C (dataset real). Extiende el rango de tamaños probado y agrega
varias semillas por arquitectura, para no confundir una arquitectura
genuinamente mejor con una que simplemente tuvo una inicialización de
pesos afortunada.
"""
import csv
import time
import torch
import numpy as np

from datos import cargar_datos, preparar_dataset, desnormalizar_y
from modelo import RedBHA
from entrenamiento import entrenar

# ─────────────────────────────────────────────────────────────
ARQUITECTURAS = [
    [3, 48, 48, 1],       # la mejor de la v1, repetida para ver si se sostiene con otras semillas
    [3, 64, 64, 1],
    [3, 96, 96, 1],
    [3, 64, 32, 1],
    [3, 48, 48, 48, 1],
    [3, 64, 64, 64, 1],   # misma escala que la red de Fase B, como referencia
]
N_EPOCHS_BUSQUEDA = 8000
LR = 1e-3
PROBETAS = [20.0, 23.3, 30.0]
SEMILLAS = [0, 7, 42]
# ─────────────────────────────────────────────────────────────

X, y, probeta_id = cargar_datos()

resultados = []

for arq in ARQUITECTURAS:
    errores_todas = []  # un valor por combinación (semilla, fold)
    t_arq = time.time()

    for semilla in SEMILLAS:
        for id_val in PROBETAS:
            torch.manual_seed(semilla)
            np.random.seed(semilla)

            X_train, y_train, X_val, y_val, stats = preparar_dataset(
                X, y, probeta_id, id_val_fijo=id_val
            )

            modelo = RedBHA(capas=arq)
            entrenar(modelo, X_train, y_train, X_val, y_val,
                     N_epochs=N_EPOCHS_BUSQUEDA, lr=LR)

            modelo.eval()
            with torch.no_grad():
                y_pred_norm = modelo(X_val)
            y_pred_real = desnormalizar_y(y_pred_norm, stats).numpy()
            y_real      = desnormalizar_y(y_val,       stats).numpy()
            error = np.abs(y_pred_real[:, 0] - y_real[:, 0])

            errores_todas.append(float(error.mean()))

    errores_todas = np.array(errores_todas)
    resultados.append({
        "arquitectura": arq,
        "error_promedio": float(errores_todas.mean()),
        "error_std": float(errores_todas.std()),
        "error_min": float(errores_todas.min()),
        "error_max": float(errores_todas.max()),
        "tiempo": time.time() - t_arq,
    })
    print(f"{str(arq):22s} | promedio: {errores_todas.mean():.4f} MPa "
          f"| std: {errores_todas.std():.4f} "
          f"| min-max: [{errores_todas.min():.3f}, {errores_todas.max():.3f}] "
          f"| tiempo: {time.time()-t_arq:.1f}s")

print("\n" + "=" * 70)
print("RESUMEN ORDENADO POR ERROR PROMEDIO (3 folds x 3 semillas = 9 corridas c/u)")
print("=" * 70)
resultados_ordenados = sorted(resultados, key=lambda r: r["error_promedio"])
for r in resultados_ordenados:
    print(f"{str(r['arquitectura']):22s} -> {r['error_promedio']:.4f} MPa "
          f"(std: {r['error_std']:.4f}, min-max: [{r['error_min']:.3f}, {r['error_max']:.3f}])")

with open("busqueda_arquitectura_v2_resultados.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["arquitectura", "error_promedio_MPa", "error_std", "error_min", "error_max"])
    for r in resultados_ordenados:
        writer.writerow([str(r["arquitectura"]), r["error_promedio"], r["error_std"], r["error_min"], r["error_max"]])
print("\nResultados guardados en: busqueda_arquitectura_v2_resultados.csv")