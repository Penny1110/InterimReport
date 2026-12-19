def tau(d, v_kmh, a):
    v = v_kmh / 3.6
    brake = v*v / (2*a)
    if brake >= d:
        return None
    return (d - brake) / v

print("=" * 64)
print("场景 A：遮挡加塞   d = 3.9 m,  v = 25 km/h")
print("=" * 64)
print(f"{'减速度 a (m/s^2)':>16} {'制动位移 (m)':>14} {'反应时间 tau (ms)':>18}")
for a in (6, 7, 7.5, 8, 8.6, 9, 10, 12):
    v = 25/3.6; brake = v*v/(2*a)
    t = tau(3.9, 25, a)
    ts = "无法避免" if t is None else f"{t*1000:.1f}"
    print(f"{a:>16.1f} {brake:>14.2f} {ts:>18}")

print()
print("=" * 64)
print("反解：COLA 的 159.5 ms 对应多大的减速度？")
print("=" * 64)
d, vk, target = 3.9, 25, 0.1595
v = vk/3.6
a_implied = v*v / (2*(d - target*v))
print(f"  tau = {target*1000:.1f} ms  =>  a = {a_implied:.2f} m/s^2  ({a_implied/9.81:.2f} g)")

print()
print("=" * 64)
print("交叉验证：用同一公式复现 COLA 表 1 的其他场景")
print("=" * 64)
print(f"{'场景':<22}{'v(km/h)':>9}{'d(m)':>7}{'算得(ms)':>11}{'文中(ms)':>11}{'误差':>9}")
rows = [("跟车 35 km/h", 35.0, 10.0, 411.2),
        ("跟车 20 km/h", 20.0, 10.0, 621.8),
        ("加塞切入 25", 25.0, 4.7, 235.5),
        ("遮挡加塞 25", 25.0, 3.9, 159.5)]
for name, vk, d, paper in rows:
    t = tau(d, vk, a_implied)
    if t is None:
        print(f"{name:<22}{vk:>9.1f}{d:>7.1f}{'无法避免':>11}{paper:>11.1f}")
    else:
        err = (t*1000 - paper) / paper * 100
        print(f"{name:<22}{vk:>9.1f}{d:>7.1f}{t*1000:>11.1f}{paper:>11.1f}{err:>8.0f}%")

print()
print("=" * 64)
print("结论")
print("=" * 64)
print("  1) tau 只由 d、v、a 决定 —— 是物理约束，不是硬件指标")
print("  2) 用 a ≈ 8.6 m/s^2 (0.88g) 可精确复现 159.5 ms")
print("  3) a 在 7~10 之间时，tau 从 66 ms 变到 215 ms —— 阈值对减速度极敏感")
print("  4) 所以 159.5 ms 应理解为量级，不是精确常数")
