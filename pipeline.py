import os
import time
import torch
import pandas as pd
from coppeliasim_zmqremoteapi_client import RemoteAPIClient
import torch.nn as nn
import torch.optim as optim
import numpy as np
from pynput import keyboard
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from fastdtw import fastdtw
from scipy.spatial.distance import euclidean
from tabulate import tabulate
from datetime import datetime

# ============================
# CONFIGURACIÓN DE RUTAS
# ============================
DEMO_DIR = "demostraciones"
os.makedirs(DEMO_DIR, exist_ok=True)

# ============================
# CONEXIÓN CON COPPELIASIM
# ============================
print("🔌 Conectando con CoppeliaSim...")
client = RemoteAPIClient()
sim = client.require('sim')

sim.stopSimulation()
time.sleep(0.5)

# <-- Cambia la ruta de la escena si es necesario -->
sim.loadScene('D:/Cobots/escena/cobots_scene.ttt')
time.sleep(0.5)
sim.startSimulation()
time.sleep(0.5)
print("✅ Simulación lista.")

# ============================
# CREAR CUBO INTERACTIVO
# ============================
print("🧱 Agregando cubo de demostración...")

# createPrimitiveShape puede devolver handle -1 si falla
cubo_handle = sim.createPrimitiveShape(sim.primitiveshape_cuboid, [0.08, 0.08, 0.08], 1)
print("Cubo handle:", cubo_handle)

# usar alias (setObjectAlias) en vez de setObjectName (deprecated)
sim.setObjectAlias(cubo_handle, 'cubo_entrenamiento')
sim.setObjectInt32Param(cubo_handle, sim.shapeintparam_static, 1)
sim.setObjectFloatParam(cubo_handle, sim.shapefloatparam_mass, 0.2)
sim.setObjectPosition(cubo_handle, -1, [0.1, 0.0, 0.1])
sim.setShapeColor(cubo_handle, None, sim.colorcomponent_ambient_diffuse, [1.0, 1.0, 0.0])
sim.setObjectInt32Param(cubo_handle, sim.objintparam_visibility_layer, 65535)
sim.step()
time.sleep(0.2)
print("✅ Cubo creado (estático hasta que lo agarres).")

# ============================
# OBTENER JUNTAS DEL UR5
# ============================
ur5 = sim.getObject('/UR5')
if ur5 == -1:
    raise RuntimeError("No se encontró '/UR5' en la escena. Revisa el nombre del robot.")

all_objects = sim.getObjectsInTree(ur5, sim.handle_all, 0)
joints = [obj for obj in all_objects if sim.getObjectType(obj) == sim.object_joint_type]
print(f"🔧 Se detectaron {len(joints)} juntas.")

if len(joints) != 6:
    raise Exception("❌ Error: no se detectaron las 6 juntas del UR5 correctamente.")

# ============================
# DETECTAR EFECTOR FINAL
# ============================
print("🔍 Buscando efector final del UR5...")
children = sim.getObjectsInTree(ur5, sim.handle_all, 0)
eef = children[-1]
try:
    eef_name = sim.getObjectAlias(eef)
except Exception:
    eef_name = str(eef)
print(f"🦾 Efector final detectado: {eef_name}")

# ============================
# TELEOPERACIÓN Y AGARRE
# ============================
print("\n🎮 Control manual activo. Usa teclas:")
print(" Q/A → Joint1 | W/S → Joint2 | E/D → Joint3 | R/F → Joint4 | T/G → Joint5 | Y/H → Joint6")
print(" Z → Agarrar cubo | X → Soltar cubo | ESC → Finalizar y guardar demostración.\n")

vel = [0.0] * 6
speed = 0.05
exit_flag = False
data = []
holding = False

# mapping global para que on_release lo use
mapping = {
    'q': (0, 1), 'a': (0, -1),
    'w': (1, 1), 's': (1, -1),
    'e': (2, 1), 'd': (2, -1),
    'r': (3, 1), 'f': (3, -1),
    't': (4, 1), 'g': (4, -1),
    'y': (5, 1), 'h': (5, -1)
}

def grab_cube():
    global holding
    if not holding:
        eef_pos = sim.getObjectPosition(eef, -1)
        cubo_pos = sim.getObjectPosition(cubo_handle, -1)
        dist = np.linalg.norm(np.array(eef_pos) - np.array(cubo_pos))
        if dist < 0.20:
            sim.setObjectParent(cubo_handle, eef, True)
            holding = True
            print("🖐️ Cubo agarrado.")
        else:
            print(f"⚠️ Demasiado lejos: {dist:.3f} m (necesitas < 0.20 m)")

def release_cube():
    global holding
    if holding:
        current_pos = sim.getObjectPosition(cubo_handle, -1)
        sim.setObjectParent(cubo_handle, -1, True)
        sim.setObjectPosition(cubo_handle, -1, current_pos)
        sim.setObjectInt32Param(cubo_handle, sim.shapeintparam_static, 1)
        holding = False
        print("👐 Cubo soltado.")

def on_press(key):
    global vel
    try:
        ch = key.char
    except AttributeError:
        return
    if ch in mapping:
        idx, sign = mapping[ch]
        vel[idx] = sign * speed
    elif ch == 'z':
        grab_cube()
    elif ch == 'x':
        release_cube()

def on_release(key):
    global vel, exit_flag
    if key == keyboard.Key.esc:
        print("🚪 Fin de la demostración.")
        exit_flag = True
        return False
    try:
        ch = key.char
    except AttributeError:
        return
    if ch in mapping:
        # detener la junta correspondiente
        idx = mapping[ch][0]
        vel[idx] = 0.0

listener = keyboard.Listener(on_press=on_press, on_release=on_release)
listener.start()

try:
    while not exit_flag:
        joint_pos = [sim.getJointPosition(j) for j in joints]
        # aplicar velocidades (incrementales)
        for i in range(6):
            sim.setJointTargetPosition(joints[i], joint_pos[i] + vel[i])
        data.append(joint_pos)
        time.sleep(0.05)
except KeyboardInterrupt:
    print("⚠️ Interrupción manual.")
finally:
    listener.stop()

if len(data) < 10:
    print("⚠️ No hay suficientes datos. Vuelve a ejecutar.")
    sim.stopSimulation()
    raise SystemExit

# Guardar dataset
timestamp = datetime.now().strftime("%d_%m_%H_%M_%S")
file_path = os.path.join(DEMO_DIR, f"demo_{timestamp}.csv")
df = pd.DataFrame(data, columns=[f'joint{i+1}' for i in range(6)])
df.to_csv(file_path, index=False)
print(f"✅ Demostración guardada: '{file_path}' ({len(data)} muestras).")

# ============================
# ENTRENAMIENTO DEL MODELO
# ============================
class PolicyNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 6)
        )
    def forward(self, x):
        return self.net(x)

# Cargar TODAS las demostraciones
print("\n📂 Cargando todas las demostraciones...")
csv_files = [os.path.join(DEMO_DIR, f) for f in os.listdir(DEMO_DIR) if f.endswith('.csv')]

if not csv_files:
    print("⚠️ No hay demostraciones en la carpeta.")
    sim.stopSimulation()
    raise SystemExit

datasets = [pd.read_csv(f) for f in csv_files if len(pd.read_csv(f).columns) >= 6]
data_all = pd.concat(datasets, ignore_index=True)
print(f"✅ {len(csv_files)} demostraciones cargadas ({len(data_all)} muestras totales).")

if len(data_all) < 100:
    print("⚠️ NECESITAS MÁS DATOS. Haz al menos 5-10 demostraciones largas.")
    print(f"   Actualmente tienes: {len(data_all)} muestras (recomendado: >1000)")

# PREPARAR DATOS
X = data_all.iloc[:-1].values.astype(np.float32)
Y = data_all.iloc[1:].values.astype(np.float32)

# NORMALIZACIÓN (usar mismos parámetros para X e Y)
X_mean = X.mean(axis=0)
X_std = X.std(axis=0)
X_std[X_std == 0] = 1e-8

X_normalized = (X - X_mean) / X_std
Y_normalized = (Y - X_mean) / X_std  # mismo mean/std

X_tensor = torch.tensor(X_normalized, dtype=torch.float32)
Y_tensor = torch.tensor(Y_normalized, dtype=torch.float32)

# ENTRENAMIENTO
model = PolicyNN()
opt = optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.MSELoss()

print("\n🧠 Entrenando modelo de Behavior Cloning...")
epochs = 500
best_loss = float('inf')

for epoch in range(epochs):
    opt.zero_grad()
    pred = model(X_tensor)
    loss = loss_fn(pred, Y_tensor)
    loss.backward()
    opt.step()

    if loss.item() < best_loss:
        best_loss = loss.item()
        torch.save(model.state_dict(), 'policy_ur5_bc_best.pth')

    if epoch % 50 == 0:
        print(f" Epoch {epoch:03d} | Loss = {loss.item():.6f} | Best = {best_loss:.6f}")

torch.save(model.state_dict(), 'policy_ur5_bc.pth')
print(f"💾 Modelo guardado. Mejor loss: {best_loss:.6f}")

# ===============================================
# REPRODUCCIÓN (optimizada)
# ===============================================
print("\n🤖 Reproduciendo movimiento aprendido (optimizado)...")
sim.stopSimulation()
time.sleep(0.3)

client.setStepping(True)
# opcional: desactivar física (si quieres reproducir sin dinámica)
sim.setBoolParam(sim.boolparam_dynamics_handling_enabled, False)

sim.startSimulation()
time.sleep(0.2)

model.eval()
with torch.no_grad():
    pred_normalized = model(X_tensor).cpu().numpy()

pred = pred_normalized * X_std + X_mean
step_delay = 0.002

for step_idx in range(len(pred)):
    targets = pred[step_idx]
    for j in range(6):
        sim.setJointTargetPosition(joints[j], float(targets[j]))
    sim.step()
    if step_delay > 0:
        time.sleep(step_delay)

sim.stopSimulation()
print("✅ Reproducción terminada con éxito.")

# ============================
# CÁLCULO DE MÉTRICAS
# ============================
predicted_traj_normalized = pred_normalized
predicted_traj = pred
demo_traj = Y[:len(predicted_traj)]

mse = mean_squared_error(demo_traj, predicted_traj)
mae = mean_absolute_error(demo_traj, predicted_traj)
r2 = r2_score(demo_traj, predicted_traj)
dtw_dist, _ = fastdtw(demo_traj, predicted_traj, dist=euclidean)
eef_dist = np.mean(np.linalg.norm(demo_traj - predicted_traj, axis=1))

demo_metrics = {
    "MSE": mse,
    "MAE": mae,
    "R2": r2,
    "DTW": dtw_dist,
    "EEF_distance": eef_dist
}

print("\n📊 RESULTADOS DE EVALUACIÓN - BEHAVIOR CLONING UR5\n")
df_metrics = pd.DataFrame([demo_metrics]).T.rename(columns={0: "Valor"})
print(tabulate(df_metrics.round(6), headers="keys", tablefmt="fancy_grid"))
