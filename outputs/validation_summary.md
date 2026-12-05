# 自动验证结果

- 解码帧：4210；正常运行有效帧：2230（52.97%）。
- 映射：见 `normal/run_summary.txt`；有效帧模型残差中位数 0.0943 m，观测数 2230，有效帧数 2230。
- 有效帧角速度 P10/P50/P90：-2.5903 / -2.4950 / -2.3865 rad/s。
- 屏蔽帧：1200–1259 共 60 帧，全部为 `masked`；屏蔽运行有效帧 2185。
- 1260 后首个有效帧：基准 1260，屏蔽 1260；屏蔽后延迟 0.0000 s。
- 屏蔽前末个有效帧 1186 的段号 0；恢复段号 0。
- 满足 0.10 s 的不同主板有效状态交接：0 次。最近转场：3570 (minus) → 3597 (plus)，间隔 0.2250 s。
- 图示转场：1978 (middle) → 2010 (minus)；间隔 0.2667 s；θ 变化 -0.6565 rad，前一帧 ω × Δt = -0.6641 rad。

## 图示转场区间逐帧记录

| 帧 | 状态 | 参与板号 | θ (rad) | ω (rad/s) |
|---:|---|---|---:|---:|
| 1978 | valid | middle | -14.663650879 | -2.490168062 |
| 1979 | no_observation |  |  |  |
| 1980 | no_observation |  |  |  |
| 1981 | no_observation |  |  |  |
| 1982 | no_observation |  |  |  |
| 1983 | no_observation |  |  |  |
| 1984 | no_observation |  |  |  |
| 1985 | no_observation |  |  |  |
| 1986 | no_observation |  |  |  |
| 1987 | no_observation |  |  |  |
| 1988 | no_observation |  |  |  |
| 1989 | no_observation |  |  |  |
| 1990 | no_observation |  |  |  |
| 1991 | no_observation |  |  |  |
| 1992 | no_observation |  |  |  |
| 1993 | no_observation |  |  |  |
| 1994 | no_observation |  |  |  |
| 1995 | no_observation |  |  |  |
| 1996 | no_observation |  |  |  |
| 1997 | no_observation |  |  |  |
| 1998 | no_observation |  |  |  |
| 1999 | no_observation |  |  |  |
| 2000 | no_observation |  |  |  |
| 2001 | no_observation |  |  |  |
| 2002 | no_observation |  |  |  |
| 2003 | no_observation |  |  |  |
| 2004 | no_observation |  |  |  |
| 2005 | no_observation |  |  |  |
| 2006 | no_observation |  |  |  |
| 2007 | no_observation |  |  |  |
| 2008 | no_observation |  |  |  |
| 2009 | no_observation |  |  |  |
| 2010 | valid | minus | -15.320146569 | -2.486377090 |
