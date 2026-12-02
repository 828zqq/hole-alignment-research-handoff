# 实施计划（对应 `docs/design.md`）

每个任务都以 pytest 回归收尾，完成后提交一次。

1. **参数与协议**：`bore_sim/config.py`（几何、真值、光束、误差 A/B/C、分项随机流）、`bore_sim/protocols.py`（P1–P4 访问序列与时间戳）。
2. **五步正演**：`bore_sim/forward.py`，输出仪器可观测的 `Readings` + 名义几何 `Known` + 仅供评价和画图的 `Truth`。测试：理想闭环、偏心/换位/φ0/重力/圆度单源解析对账、随机流隔离。
3. **三基准评定**：`bore_sim/datums.py`（EndToEnd / LSQ / FirstBore），测试对共同平移和倾斜不变。
4. **Gen-0 路线 A**：`bore_sim/solvers/route_a.py`（逐次访问消偏心 + 参考回测外推校正）。
5. **统一求解器**：`bore_sim/solvers/unified.py`，按选项覆盖路线 B 与 Gen-1~Gen-4（柔性共享偏心、重力弯曲 + 三棱圆 + 径切向加权、平滑漂移 + GCV、两阶段稳健 IRLS + 参考回测落座跳变），输出后验不确定度与诊断。
6. **评价与实验**：`bore_sim/metrics.py`、`bore_sim/experiments.py`（Monte Carlo 消融），`run_ablation.py` 命令行入口。
7. **网页展示**：`web/server.py`（标准库 HTTP + JSON 接口）、`web/static/`（Plotly.js 三维图、读数图、结果表、Monte Carlo 面板；“展示模式”不调用求解器）。
8. **说明文档**：`README.md`（运行方式、参数、坐标系、版本差异、已验证结论）。
