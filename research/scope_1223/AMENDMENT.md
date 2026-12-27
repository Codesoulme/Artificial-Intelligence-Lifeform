# T1223 · 独立复算脚本更名修订

主测第一批提示门的两个条件已经写出，首次尝试独立复核时，recover 内表示诊断计数的字典 d 被同名整数循环变量覆盖。执行到留出组时抛出 TypeError，尚未完成这批独立计分。将变位步长改名为 stride，先在单独副本复核，测量期间保留原始文件和预锁清单。模型、题目、轨迹、主计分、验收门槛和停止条件均不变。完成后仅将下方修订纳入发布的 [独立复算](verify.py)，按原始字节与改名后字节校验。下列指纹按 LF 计算。

- 原始脚本 SHA-256 为 6c78899c2e5d861f48cc9ae9a5d0ff6032c6340ee401cb1b835e2946f9a29f71
- 修订脚本 SHA-256 为 5baf10323dd7dd5768a86764f931ea5bbf3414a176b19b02370d417ecc922775

~~~diff
--- verify.py.initial
+++ verify.py
@@ -130,9 +130,9 @@
         for y in range(4):
-            for d in (2,1):
-                if d==1 and q not in seen:continue
-                src=[(q[0],q[1]^d,c),(q[0]^d,q[1],c)]
+            for stride in (2,1):
+                if stride==1 and q not in seen:continue
+                src=[(q[0],q[1]^stride,c),(q[0]^stride,q[1],c)]
                 if c==35:src.reverse()
-                if d==1:assert all((a,q,y) in exact for a in src)
+                if stride==1:assert all((a,q,y) in exact for a in src)
                 yes,no=[bank[a,q,y] for a in src]
-                kind='exact' if d==1 else 'trained' if q in seen else 'held'
+                kind='exact' if stride==1 else 'trained' if q in seen else 'held'
                 if kind=='held':
~~~

## 资源中断

首次测量批处理达到自动重试上限，停在第 67 个有效作业之后。确认会话终止、无 Python 进程、最后回执为监控超限并检查 4,182 条停机路径后，按原限制重启批处理。只执行剩余五项，原有效记录和所有失败回执保留。未将预检和重试等待计入作业时长。
