from pathlib import Path
import pandas as pd
import subprocess,sys
p=Path("物理验证.md")
s=p.read_text()
table=subprocess.check_output([sys.executable,'budget_table.py'],text=True).strip()
s=s.replace('{{J}}','''上一轮参数直接移植后，12、15、20 档的全部模型以及 25 档的 BA、FNA 超限，合计 17/25。20 档实际为 20.03–20.21。对受影响的四档，把每个模型的两项增益一并乘以 0.90 后实测。30 档保留原参数。以下 25 组全部满足对应上限。误差为 mm。

'''+table)
s=s.replace('{{J_RESULT}}','''**BA 在中间档的这组参数下表现最好，优势取决于对手。** 12、15 档 IIR2 和 SNA 都更准。20、25 档 BA 的均值最低，相对 IIR2 分别领先 0.69、1.26 mm，相对 FNA 领先 2.56、1.67 mm，相对 EMA 却仅领先 0.15、0.06 mm。30 档 FNA 反超 BA 0.40 mm。20 档即使 BA 的全程误差最低，FNA 的反转后误差仍更小，分别为 21.45 和 19.82 mm。

**解释边界**　补测是看到超限后采取的统一调整。它在相同的组均上限下比较具体控制参数，未用物理仿真重新寻找每个模型在上限内的最优点。20 档实际只用到约 18。不能把上述档位解读为 BA 的固有最优区间。''')
p.write_text(s)
assert '{{' not in s
