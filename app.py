import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import matplotlib.patches as patches
import matplotlib.cm as cm

# 網頁基本設定
st.set_page_config(
    page_title="12吋晶圓軟烤 (Soft Bake) 數值模擬器",
    layout="wide",
    initial_sidebar_state="expanded"
)

class WaferSoftBakeModel:
    def __init__(self, N_2d=35, N_3d=11, wafer_radius_mm=150.0, h0_nm=500.0, c0_pct=75.0):
        self.R_mm = wafer_radius_mm
        self.h0_nm = h0_nm
        self.c0 = c0_pct / 100.0

        self.N_2d = N_2d
        x2 = np.linspace(-self.R_mm, self.R_mm, N_2d)
        y2 = np.linspace(-self.R_mm, self.R_mm, N_2d)
        self.X2, self.Y2 = np.meshgrid(x2, y2)
        self.r2 = np.sqrt(self.X2**2 + self.Y2**2)
        self.mask2 = self.r2 <= self.R_mm
        self.dx2 = x2[1] - x2[0]

        self.N_3d = N_3d
        x3 = np.linspace(-self.R_mm * 0.88, self.R_mm * 0.88, N_3d)
        y3 = np.linspace(-self.R_mm * 0.88, self.R_mm * 0.88, N_3d)
        self.X3, self.Y3 = np.meshgrid(x3, y3)
        self.r3 = np.sqrt(self.X3**2 + self.Y3**2)
        self.mask3 = self.r3 <= self.R_mm
        self.dx3 = x3[1] - x3[0]
        self.bar_w = (x3[1] - x3[0]) * 0.82

    def _laplacian_2d(self, field, dx):
        lap = np.zeros_like(field)
        lap[1:-1, 1:-1] = (
            field[2:, 1:-1] + field[:-2, 1:-1] +
            field[1:-1, 2:] + field[1:-1, :-2] -
            4.0 * field[1:-1, 1:-1]
        ) / (dx ** 2)
        return lap

    def _rk4_decay_step(self, y, k_rate, dt):
        k1 = -k_rate * y
        k2 = -k_rate * (y + 0.5 * dt * k1)
        k3 = -k_rate * (y + 0.5 * dt * k2)
        k4 = -k_rate * (y + dt * k3)
        return y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def _step_physics(self, r_arr, dx, set_temp_c, total_time_s, dt):
        R_gas = 8.314
        D0 = 5.0e-3
        Ea = 5.2e4
        Ad = 1.2e11
        Ed = 1.05e5

        nt = int(round(total_time_s / dt))
        T_hist, C_hist, PAG_hist, Err_hist = [], [], [], []
        T_center_hist, T_edge_hist = [], []
        M_rk4_mean_hist, M_exact_mean_hist = [], []
        D_hist, rate_C_hist = [], []
        kd_hist, rate_M_hist = [], []

        T_field = np.full_like(r_arr, 23.0)
        C_field = np.full_like(r_arr, self.c0)
        M_rk4 = np.ones_like(r_arr)
        M_exact = np.ones_like(r_arr)

        r_norm = np.clip(r_arr / self.R_mm, 0, 1)
        T_target = set_temp_c - 6.0 * (r_norm ** 2.0)

        tau_heat = 8.0
        alpha_T = 20.0

        mid = r_arr.shape[0] // 2
        edge_idx = (mid, 0)

        for _ in range(nt + 1):
            T_hist.append(T_field.copy())
            C_hist.append(C_field.copy() * 100.0)
            PAG_hist.append(np.mean(M_rk4) * 100.0)
            Err_hist.append(np.max(np.abs(M_rk4 - M_exact)))
            T_center_hist.append(T_field[mid, mid])
            T_edge_hist.append(T_field[edge_idx])
            M_rk4_mean_hist.append(np.mean(M_rk4) * 100.0)
            M_exact_mean_hist.append(np.mean(M_exact) * 100.0)

            T_k = T_field + 273.15
            D_local = D0 * np.exp(-Ea / (R_gas * T_k)) * 1.7e8
            kd_local = Ad * np.exp(-Ed / (R_gas * T_k))

            D_mean = np.mean(D_local)
            C_mean = np.mean(C_field)
            kd_mean = np.mean(kd_local)
            M_mean = np.mean(M_rk4)

            D_hist.append(D_mean)
            rate_C_hist.append(D_mean * C_mean * 100.0)
            kd_hist.append(kd_mean)
            rate_M_hist.append(kd_mean * M_mean * 100.0)

            lap_T = self._laplacian_2d(T_field, dx)
            dT_dt = (T_target - T_field) / tau_heat + alpha_T * lap_T
            T_field = T_field + dt * dT_dt

            C_field = self._rk4_decay_step(C_field, D_local, dt)
            M_rk4 = self._rk4_decay_step(M_rk4, kd_local, dt)
            M_exact = M_exact * np.exp(-kd_local * dt)

        return (T_hist, C_hist, PAG_hist, Err_hist,
                T_center_hist, T_edge_hist, M_rk4_mean_hist, M_exact_mean_hist,
                D_hist, rate_C_hist, kd_hist, rate_M_hist)

    def simulate(self, set_temp_c=105.0, total_time_s=45.0, dt=0.5):
        nt = int(round(total_time_s / dt))
        times = np.linspace(0, total_time_s, nt + 1)

        (T2_hist, C2_hist, PAG_hist, Err_hist,
         T_c_hist, T_e_hist, M_rk4_hist, M_ex_hist,
         D_hist, rate_C_hist, kd_hist, rate_M_hist) = self._step_physics(
            self.r2, self.dx2, set_temp_c, total_time_s, dt
        )
        T3_hist, C3_hist, _, _, _, _, _, _, _, _, _, _ = self._step_physics(
            self.r3, self.dx3, set_temp_c, total_time_s, dt
        )

        T2_masked = [np.where(self.mask2, T, np.nan) for T in T2_hist]
        C2_masked = [np.where(self.mask2, C, np.nan) for C in C2_hist]

        return (times, T2_masked, C2_masked, T3_hist, C3_hist,
                PAG_hist, Err_hist, T_c_hist, T_e_hist, M_rk4_hist, M_ex_hist,
                D_hist, rate_C_hist, kd_hist, rate_M_hist)

@st.cache_data
def run_cached_sim(T_set, t_total, dt):
    model = WaferSoftBakeModel(N_2d=35, N_3d=11, wafer_radius_mm=150.0, h0_nm=500.0, c0_pct=75.0)
    return model, model.simulate(T_set, t_total, dt=dt)

# ================= 側邊欄控制面板 =================
st.sidebar.title("製程參數與數值模型")
st.sidebar.markdown("""
**【預設晶圓與光阻規格】**
* 晶圓尺寸：12 吋 (300 mm)
* 光阻種類：正型化學增幅 (CAR)
* 溶劑體系：PGMEA
* 初始膜厚：500 nm / 初始溶劑：75 %

**【採用之數值分析方法】**
* 溫度場：2D FDM + Forward Euler
* 溶劑/感光劑：4th-order Runge-Kutta (RK4)
""")
st.sidebar.divider()

T_set = st.sidebar.slider("加熱板設定溫度 (°C)", min_value=90.0, max_value=160.0, value=105.0, step=1.0)
t_total = st.sidebar.slider("軟烤總時間 (秒)", min_value=30, max_value=60, value=45, step=1)
dt = st.sidebar.select_slider(
    "時間步長 dt (秒)",
    options=[0.1, 0.2, 0.5, 1.0],
    value=0.5,
    help="步長越小，RK4 與歐拉法精度越高，但總計算步數會增加。"
)
st.sidebar.caption(f"目前總迭代步數：{int(round(t_total / dt))} 步")

# 執行物理模擬
model, sim_data = run_cached_sim(T_set, t_total, dt)
(times, T2_hist, C2_hist, T3_hist, C3_hist,
 PAG_hist, Err_hist, T_c_hist, T_e_hist,
 M_rk4_hist, M_ex_hist,
 D_hist, rate_C_hist, kd_hist, rate_M_hist) = sim_data

# ================= 主畫面標題與分頁 =================
st.title("12 吋晶圓軟烤 (Soft Bake) — 2D FDM / RK4 數值與微觀動態模擬器")

tab1, tab2, tab3 = st.tabs([
    "📊 6宮格微觀與宏觀動態模擬",
    "🎯 RK4 數值誤差驗證分析",
    "⚖️ 反應速率動力學競爭分析"
])

# 固定微觀粒子座標
np.random.seed(42)
num_particles = 60
px_base = np.random.uniform(0.05, 0.95, num_particles)
py_base = np.random.uniform(0.06, 0.94, num_particles)

def plot_main_6panel(idx):
    t_now = times[idx]
    T2 = T2_hist[idx]
    C2 = C2_hist[idx]
    T3 = T3_hist[idx]
    C3 = C3_hist[idx]
    pag_now = PAG_hist[idx]
    c_avg = np.nanmean(C2)
    h_now = model.h0_nm * (0.25 + (c_avg / 100.0))

    fig = Figure(figsize=(12.5, 7.3), dpi=90)
    ax_T2d = fig.add_subplot(2, 3, 1)
    ax_T3d = fig.add_subplot(2, 3, 2, projection='3d')
    ax_Euler = fig.add_subplot(2, 3, 3)
    ax_C2d = fig.add_subplot(2, 3, 4)
    ax_C3d = fig.add_subplot(2, 3, 5, projection='3d')
    ax_Side = fig.add_subplot(2, 3, 6)

    cmap = cm.jet
    norm_T = plt.Normalize(vmin=23, vmax=T_set)
    norm_C = plt.Normalize(vmin=0, vmax=75)
    mask3 = model.mask3
    x3 = model.X3[mask3] - model.bar_w / 2
    y3 = model.Y3[mask3] - model.bar_w / 2
    z3 = np.zeros_like(x3)

    # 1. 2D 溫度
    im_T = ax_T2d.imshow(T2, extent=[-150, 150, -150, 150], origin='lower', cmap=cmap, vmin=23, vmax=T_set)
    ax_T2d.set_title(f"1. 2D Temperature Field (t={t_now:.1f}s)")
    ax_T2d.set_xlabel("X (mm)")
    ax_T2d.set_ylabel("Y (mm)")
    fig.colorbar(im_T, ax=ax_T2d, fraction=0.046, pad=0.04, label="°C")

    # 2. 3D 溫度
    dz_T = T3[mask3]
    ax_T3d.bar3d(x3, y3, z3, model.bar_w, model.bar_w, dz_T, color=cmap(norm_T(dz_T)), shade=True, edgecolor='none')
    ax_T3d.set_title("2. 3D Temperature Distribution")
    ax_T3d.set_zlim(0, T_set + 10)
    ax_T3d.view_init(elev=28, azim=-45)

    # 3. 溫升曲線
    ax_Euler.plot(times[:idx+1], T_c_hist[:idx+1], 'r-', lw=2, label='Center (r=0mm)')
    ax_Euler.plot(times[:idx+1], T_e_hist[:idx+1], 'b--', lw=2, label='Edge (r=150mm)')
    ax_Euler.axhline(T_set, color='gray', linestyle=':', label=f'Target {T_set:.0f}°C')
    ax_Euler.set_title(f"3. Heating Curve (dt={dt}s)")
    ax_Euler.set_xlabel("Time t (s)")
    ax_Euler.set_ylabel("Temperature (°C)")
    ax_Euler.set_xlim(0, times[-1])
    ax_Euler.set_ylim(18, T_set + 10)
    ax_Euler.grid(True, linestyle='--', alpha=0.5)
    ax_Euler.legend(loc='lower right', fontsize=8)

    # 4. 2D 溶劑濃度
    im_C = ax_C2d.imshow(C2, extent=[-150, 150, -150, 150], origin='lower', cmap=cmap, vmin=0, vmax=75)
    ax_C2d.set_title(f"4. 2D Solvent Concentration (t={t_now:.1f}s)")
    ax_C2d.set_xlabel("X (mm)")
    ax_C2d.set_ylabel("Y (mm)")
    fig.colorbar(im_C, ax=ax_C2d, fraction=0.046, pad=0.04, label="%")

    # 5. 3D 溶劑濃度
    dz_C = C3[mask3]
    ax_C3d.bar3d(x3, y3, z3, model.bar_w, model.bar_w, dz_C, color=cmap(norm_C(dz_C)), shade=True, edgecolor='none')
    ax_C3d.set_title("5. 3D Solvent Distribution")
    ax_C3d.set_zlim(0, 80)
    ax_C3d.view_init(elev=28, azim=-45)

    # 6. 光阻微觀截面
    ax_Side.add_patch(patches.Rectangle((0, -80), 100, 80, facecolor='#7f8c8d', edgecolor='#34495e'))
    ax_Side.text(50, -40, "Si Wafer Substrate", ha='center', va='center', color='white', fontsize=9, fontweight='bold')
    alpha_water = np.clip(0.15 + 0.65 * (c_avg / 75.0), 0.15, 0.8)
    ax_Side.add_patch(patches.Rectangle((0, 0), 100, h_now, facecolor='#3498db', alpha=alpha_water, edgecolor='#2980b9', lw=1.5))

    py_curr = py_base * (h_now * 0.92) + 8
    alive_count = int(num_particles * (pag_now / 100.0))
    colors_p = ['#e74c3c' if i < alive_count else '#95a5a6' for i in range(num_particles)]
    ax_Side.scatter(px_base * 100, py_curr, c=colors_p, s=28, edgecolors='white', linewidths=0.5, zorder=5)

    if c_avg > 5:
        for ax_x in [25, 50, 75]:
            ax_Side.annotate('', xy=(ax_x, h_now + 65), xytext=(ax_x, h_now + 10),
                             arrowprops=dict(arrowstyle="->", color='#2980b9', lw=1.5, alpha=alpha_water))

    ax_Side.set_title(f"6. Resist Cross-Section (h={h_now:.0f} nm)")
    ax_Side.set_xlim(0, 100)
    ax_Side.set_ylim(-80, 620)
    ax_Side.set_ylabel("Film Thickness h (nm)")
    ax_Side.set_xticks([])
    ax_Side.text(50, 560, f"Blue: PGMEA ({c_avg:.1f}%) | Red: PAG ({pag_now:.1f}%)",
                 ha='center', fontsize=8, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#bdc3c7"))

    fig.tight_layout(pad=1.8)
    return fig

# ---- 分頁 1：6 宮格主模擬 ----
with tab1:
    col_t, col_btn = st.columns([4, 1])
    with col_t:
        selected_time = st.slider("拖曳查看任意時間點 (秒)", 0.0, float(t_total), float(t_total), step=float(dt))
        frame_idx = min(int(round(selected_time / dt)), len(times) - 1)
    with col_btn:
        st.write("")
        play_btn = st.button("▶️ 自動播放動畫", use_container_width=True)

    mid = model.N_2d // 2
    plot_slot = st.empty()
    metrics_slot = st.empty()

    def render_step(idx):
        t_now = times[idx]
        c_avg = np.nanmean(C2_hist[idx])
        h_now = model.h0_nm * (0.25 + (c_avg / 100.0))
        with metrics_slot.container():
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("目前時間", f"{t_now:.1f} s")
            m2.metric("晶圓中心溫度", f"{T2_hist[idx][mid, mid]:.1f} °C")
            m3.metric("平均殘留溶劑", f"{c_avg:.1f} %")
            m4.metric("預估膜厚 h(t)", f"{h_now:.1f} nm")
            m5.metric("PAG 存活率 (RK4)", f"{PAG_hist[idx]:.2f} %")
        plot_slot.pyplot(plot_main_6panel(idx))

    if play_btn:
        # 依 dt 自動決定動畫跳格步距，維持約 18~20 幀的流暢播放
        anim_step = max(1, len(times) // 18)
        for i in range(0, len(times), anim_step):
            render_step(i)
        render_step(len(times) - 1)
    else:
        render_step(frame_idx)

# ---- 分頁 2：RK4 誤差驗證 (隨時間同步繪製) ----
with tab2:
    st.subheader(f"RK4 演算法精度驗證分析 (目前 t = {times[frame_idx]:.1f} s | dt = {dt} s)")
    fig_rk4 = Figure(figsize=(11, 4.5), dpi=90)
    ax1 = fig_rk4.add_subplot(1, 2, 1)
    ax2 = fig_rk4.add_subplot(1, 2, 2)

    t_slice = times[:frame_idx + 1]
    sample_stride = max(1, len(times) // 30)
    ax1.plot(t_slice, M_ex_hist[:frame_idx + 1], 'k-', lw=2.5, label='Analytical Exact')
    ax1.plot(times[:frame_idx + 1:sample_stride], M_rk4_hist[:frame_idx + 1:sample_stride], 'ro', markersize=5, label='RK4 Sample Points')
    ax1.set_title("PAG Survival Rate M(t): RK4 vs Exact")
    ax1.set_xlabel("Time t (s)")
    ax1.set_ylabel("Survival Rate (%)")
    ax1.set_xlim(0, times[-1])
    ax1.set_ylim(0, 105)
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend()

    err_safe = np.maximum(Err_hist[:frame_idx + 1], 1e-16)
    ax2.semilogy(t_slice, err_safe, 'b-s', markersize=3, lw=1.5)
    ax2.set_title("RK4 Max Absolute Error |M_RK4 - M_exact|")
    ax2.set_xlabel("Time t (s)")
    ax2.set_ylabel("Absolute Error (Log Scale)")
    ax2.set_xlim(0, times[-1])
    ax2.grid(True, which="both", linestyle='--', alpha=0.6)

    fig_rk4.tight_layout()
    st.pyplot(fig_rk4)
    st.info(f"截至目前時間（{times[frame_idx]:.1f} s，步長 `dt = {dt} s`）的最大絕對誤差為：**`{max(Err_hist[:frame_idx + 1]):.2e}`**")

# ---- 分頁 3：動力學競爭分析 (隨時間同步繪製) ----
with tab3:
    st.subheader(f"反應速率動力學競爭分析 (目前 t = {times[frame_idx]:.1f} s | dt = {dt} s)")
    fig_kin = Figure(figsize=(12, 4.8), dpi=90)
    ax1 = fig_kin.add_subplot(1, 2, 1)
    ax2 = fig_kin.add_subplot(1, 2, 2)

    C_avg_list = [np.nanmean(C) for C in C2_hist]
    t_slice = times[:frame_idx + 1]

    # 左圖：溶劑擴散動力學
    ax1_r = ax1.twinx()
    l1, = ax1.plot(t_slice, rate_C_hist[:frame_idx + 1], 'g-', lw=2.5, label='Apparent Rate D(T)·Cs (%/s)')
    l2, = ax1_r.plot(t_slice, C_avg_list[:frame_idx + 1], 'b--', lw=1.8, label='Residual Solvent Cs (%)')
    max_D = max(D_hist) if max(D_hist) > 0 else 1.0
    l3, = ax1_r.plot(t_slice, np.array(D_hist[:frame_idx + 1]) / max_D * 100, 'r:', lw=1.8, label='Normalized D(T) (%)')

    ax1.set_title("Solvent Diffusion Kinetics: D(T) vs Cs(t)")
    ax1.set_xlabel("Time t (s)")
    ax1.set_ylabel("Apparent Evaporation Rate (%/s)", color='g')
    ax1_r.set_ylabel("Concentration / Normalized D(T) (%)")
    ax1.set_xlim(0, times[-1])
    ax1_r.set_ylim(0, 105)
    ax1.grid(True, linestyle='--', alpha=0.5)
    ax1.legend(handles=[l1, l2, l3], loc='center right', fontsize=8)

    # 右圖：感光劑熱解動力學
    ax2_r = ax2.twinx()
    r1, = ax2.plot(t_slice, rate_M_hist[:frame_idx + 1], 'm-', lw=2.5, label='Apparent Rate kd(T)·M (%/s)')
    r2, = ax2_r.plot(t_slice, PAG_hist[:frame_idx + 1], 'c--', lw=1.8, label='PAG Survival Rate M (%)')
    max_kd = max(kd_hist) if max(kd_hist) > 0 else 1.0
    r3, = ax2_r.plot(t_slice, np.array(kd_hist[:frame_idx + 1]) / max_kd * 100, 'r:', lw=1.8, label='Normalized kd(T) (%)')

    ax2.set_title("PAG Thermal Decomposition Kinetics: kd(T) vs M(t)")
    ax2.set_xlabel("Time t (s)")
    ax2.set_ylabel("Apparent Decomp. Rate (%/s)", color='m')
    ax2_r.set_ylabel("Survival Rate / Normalized kd(T) (%)")
    ax2.set_xlim(0, times[-1])
    ax2_r.set_ylim(0, 105)
    ax2.grid(True, linestyle='--', alpha=0.5)
    ax2.legend(handles=[r1, r2, r3], loc='center right', fontsize=8)

    fig_kin.tight_layout()
    st.pyplot(fig_kin)