"""
buscar_arquitectura.py — Búsqueda de arquitectura óptima para la red de
Fase C, usando el dataset real (90 puntos / 3 probetas).

Evalúa cada arquitectura candidata con leave-one-out sobre las 3 probetas
(cada roca se deja afuera una vez) y promedia el error de validación
entre los 3 folds, para no elegir una arquitectura que solo le viene
bien a una probeta en particular.

Para correr: python buscar_arquitectura.py (desde NN_vert)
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
    [3, 8, 1],
    [3, 16, 1],
    [3, 24, 1],
    [3, 32, 1],
    [3, 48, 1],
    [3, 8, 8, 1],
    [3, 16, 16, 1],
    [3, 24, 24, 1],
    [3, 32, 32, 1],
    [3,48,48,1],
]
N_EPOCHS_BUSQUEDA = 7500
LR = 1e-3
PROBETAS = [20.0, 23.3, 30.0]   # las 3 rocas (UCS nominal), una por fold
# ─────────────────────────────────────────────────────────────

X, y, probeta_id = cargar_datos()

resultados = []

for arq in ARQUITECTURAS:
    errores_medios = []
    errores_rel_max = []
    t_arq = time.time()

    for id_val in PROBETAS:
        torch.manual_seed(42)
        np.random.seed(42)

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
        rango = np.abs(y_real[:, 0]).max() + 1e-10
        err_rel = error / rango * 100

        errores_medios.append(float(error.mean()))
        errores_rel_max.append(float(err_rel.max()))

    resultados.append({
        "arquitectura": arq,
        "error_medio_promedio": float(np.mean(errores_medios)),
        "error_medio_por_fold": errores_medios,
        "error_rel_max_promedio": float(np.mean(errores_rel_max)),
        "tiempo": time.time() - t_arq,
    })
    print(f"{str(arq):20s} | error medio prom: {np.mean(errores_medios):.4f} MPa "
          f"| error rel max prom: {np.mean(errores_rel_max):.2f}% "
          f"| folds: {[f'{e:.3f}' for e in errores_medios]} "
          f"| tiempo: {time.time()-t_arq:.1f}s")

print("\n" + "=" * 70)
print("RESUMEN ORDENADO POR ERROR MEDIO PROMEDIO (3 folds)")
print("=" * 70)
resultados_ordenados = sorted(resultados, key=lambda r: r["error_medio_promedio"])
for r in resultados_ordenados:
    print(f"{str(r['arquitectura']):20s} -> {r['error_medio_promedio']:.4f} MPa "
          f"(rel max prom: {r['error_rel_max_promedio']:.2f}%)")

with open("busqueda_arquitectura_resultados.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["arquitectura", "error_medio_promedio_MPa", "error_rel_max_promedio_pct",
                      "error_medio_fold_UCS20", "error_medio_fold_UCS23.3", "error_medio_fold_UCS30"])
    for r in resultados_ordenados:
        writer.writerow([str(r["arquitectura"]), r["error_medio_promedio"], r["error_rel_max_promedio"],
                          *r["error_medio_por_fold"]])
print("\nResultados guardados en: busqueda_arquitectura_resultados.csv")