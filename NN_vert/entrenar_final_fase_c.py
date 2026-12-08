"""
entrenar_final_fase_c.py — Validación leave-one-out final (arquitectura
[3,64,64,1] ya elegida) + entrenamiento del modelo final con las 3
probetas completas.

Validación: para cada una de las 3 probetas, se entrena con las otras
dos y se predice sobre la dejada afuera. Las predicciones "fuera de
muestra" de las 3 corridas se juntan en un solo conjunto de 90 puntos
(cada punto predicho exactamente una vez, nunca visto en su propio
entrenamiento) y sobre ESE conjunto combinado se calculan las métricas
finales — es la forma estándar de reportar leave-one-out.

Modelo final: se reentrena una vez más con las 3 probetas completas (sin
dejar ninguna afuera), para aprovechar todos los datos reales disponibles
en el modelo que se guarda en modelos/. Este entrenamiento final NO usa
L-BFGS (solo Adam): como no tiene validación real (train y val son el
mismo conjunto), L-BFGS solo serviría para memorizar más los 90 puntos,
no aporta nada reportable.
"""
import torch
import numpy as np
import matplotlib.pyplot as plt

from config import ARQUITECTURA, N_EPOCHS, LR_ADAM
from datos import cargar_datos, preparar_dataset, desnormalizar_y
from modelo import RedBHA
import entrenamiento
from entrenamiento import entrenar

SEMILLA = 42
PROBETAS = [20.0, 23.3, 30.0]

X, y, probeta_id = cargar_datos()

# ═══════════════════════════════════════════════════════════════
# VALIDACIÓN LEAVE-ONE-OUT
# ═══════════════════════════════════════════════════════════════
y_real_oof = []
y_pred_oof = []

for id_val in PROBETAS:
    torch.manual_seed(SEMILLA)
    np.random.seed(SEMILLA)

    X_train, y_train, X_val, y_val, stats = preparar_dataset(
        X, y, probeta_id, id_val_fijo=id_val
    )

    modelo = RedBHA(capas=ARQUITECTURA)
    print(f"\n--- Fold validación = probeta UCS nominal {id_val} ---")
    entrenar(modelo, X_train, y_train, X_val, y_val,
             N_epochs=N_EPOCHS, lr=LR_ADAM)

    modelo.eval()
    with torch.no_grad():
        y_pred_norm = modelo(X_val)
    y_pred_real = desnormalizar_y(y_pred_norm, stats).numpy()[:, 0]
    y_real      = desnormalizar_y(y_val,       stats).numpy()[:, 0]

    
    error_fold = np.abs(y_pred_real - y_real)
    print(f"  Fold UCS nominal {id_val}: error medio = {error_fold.mean():.4f} MPa | error max = {error_fold.max():.4f} MPa")

    y_real_oof.append(y_real)
    y_pred_oof.append(y_pred_real)

y_real_oof = np.concatenate(y_real_oof)
y_pred_oof = np.concatenate(y_pred_oof)

error = y_pred_oof - y_real_oof
rmse = np.sqrt(np.mean(error**2))
mae  = np.mean(np.abs(error))
ss_res = np.sum(error**2)
ss_tot = np.sum((y_real_oof - y_real_oof.mean())**2)
r2 = 1 - ss_res / ss_tot
aape = np.mean(np.abs(error / y_real_oof)) * 100
error_max = np.max(np.abs(error))

print("\n" + "=" * 70)
print("MÉTRICAS LEAVE-ONE-OUT (90 puntos, cada uno predicho fuera de muestra)")
print("=" * 70)
print(f"RMSE = {rmse:.4f} MPa")
print(f"MAE  = {mae:.4f} MPa")
print(f"R2   = {r2:.6f}")
print(f"AAPE = {aape:.3f}%")
print(f"Error maximo absoluto = {error_max:.4f} MPa")

# ═══════════════════════════════════════════════════════════════
# MODELO FINAL (3 probetas completas, sin validación propia, solo Adam)
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("ENTRENAMIENTO DEL MODELO FINAL (3 probetas completas)")
print("=" * 70)

torch.manual_seed(SEMILLA)
np.random.seed(SEMILLA)

X_min = X.min(axis=0); X_max = X.max(axis=0)
y_min = y.min(axis=0); y_max = y.max(axis=0)
stats_final = {'X_min': X_min, 'X_max': X_max, 'y_min': y_min, 'y_max': y_max}
X_norm = (X - X_min) / (X_max - X_min + 1e-8)
y_norm = (y - y_min) / (y_max - y_min + 1e-8)
X_todo = torch.tensor(X_norm, dtype=torch.float32)
y_todo = torch.tensor(y_norm, dtype=torch.float32)

modelo_final = RedBHA(capas=ARQUITECTURA)

entrenamiento.N_LBFGS = 0   # para el modelo final no corremos L-BFGS, solo Adam
historial_train_final, historial_val_final = entrenar(
    modelo_final, X_todo, y_todo, X_todo, y_todo,
    N_epochs=N_EPOCHS, lr=LR_ADAM
)

torch.save({
    'model_state_dict': modelo_final.state_dict(),
    'stats': stats_final,
    'capas': ARQUITECTURA
}, "modelos/modelo_vert_WOB_RPM_ROP_UCS.pth")
print("\nModelo final guardado en: modelos/modelo_vert_WOB_RPM_ROP_UCS.pth")

# ═══════════════════════════════════════════════════════════════
# FIGURA
# ═══════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
fig.suptitle("Evaluación Red Neuronal UCS", fontsize=14)

axes[0].hist(error, bins=20, color='steelblue', edgecolor='white')
axes[0].set_xlabel("Error [MPa]")
axes[0].set_ylabel("Cantidad de puntos")
axes[0].set_title("Distribución del error (leave-one-out)")
axes[0].grid(True)

N_adam_final = len(historial_train_final)
axes[1].plot(range(N_adam_final), historial_train_final, label="Train (Adam)")
axes[1].plot(range(len(historial_val_final)), historial_val_final, label="Val (Adam)")
axes[1].set_yscale('log')
axes[1].set_xlabel("Epoch / Iteración")
axes[1].set_ylabel("Loss MSE (log)")
axes[1].set_title("Convergencia (modelo final, sin holdout)")
axes[1].legend()
axes[1].grid(True)

fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig("figuras/resultado_nn_vert.png", dpi=150)
print("\nFigura guardada en: figuras/resultado_nn_vert.png")
