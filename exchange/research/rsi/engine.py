"""Ядро полного перебора: все (U, L) из 1..99 и все 256 механик за один проход по истории.

Осциллятор x ∈ [0, 100]. Уровень k «под» осциллятором, если x > k; idx = число таких уровней. Событие k↑ — уровень стал
«под», k↓ — перестал. Четыре события U↑ U↓ L↑ L↓ (коды 0..3). Механика назначает каждому: −1 Short, 0 Flat, +1 Long
или None (не реагировать). Позиция после бара = назначение последнего события с назначением, поэтому

    результат = Σ a_e · R_e,    стороны = Σ |a_e − a_e'| · N_ee' + Σ |a_e| · N_ee,

где R_e — лог-доходность за время, пока последним было e; N_ee' — число переходов; N_ee — стороны на роллах (по две).
Проход собирает R и N по кварталам для каждого набора активных событий (маски), затем любая механика — алгебра.
Конфликт (за бар пересечены оба уровня) решает порядок пути: действует уровень, пересечённый последним; при U = L — U.
Сигнал — по закрытию бара t, исполнение — по открытию t+1."""
import itertools

import numpy as np
from numba import njit

# Маски с точностью до перестановки ролей U↔L: механика (a,b,c,d) в точке (U,L) — это (c,d,a,b) в точке (L,U).
MASKS = ((0, 1), (0, 2), (0, 3), (1, 3), (0, 1, 2), (0, 1, 3), (0, 1, 2, 3))
NQ = 48                                                        # кварталы 2015Q1..2026Q4


@njit(cache=True, fastmath=True, inline="always")
def _row(R, N, g, X, to, eo, t2, e2, i, j):
    """Строка клеток i..j переходит в состояние g. Прежнее состояние — позднее из событий (to, eo) и (t2, e2)."""
    for k in range(i, j):
        s = np.int32(eo) if to > t2[k] else e2[k]
        for f in range(4):
            if f != g:
                m = np.float32(s == f); R[f, k] += m * X; N[f, g, k] += m
        R[g, k] -= np.float32(s != g) * X; N[g, g, k] += np.float32(s == 4)


@njit(cache=True, fastmath=True)
def scan(idx, lo, quarter, roll, act):
    """idx[t] — число уровней под осциллятором на закрытии t (−1 — нет значения); lo — лог-цена открытия; act[4] —
    активные события. → R[q,e,U,L], N[q,e,e',U,L] (индекс U, L — уровень − 1).

    Состояние клетки не хранится: это более позднее из последнего события уровня U и последнего события уровня L.
    Ключ времени упорядочивает события внутри бара по пути осциллятора, при U = L первенство у U."""
    n = len(idx); z = np.float32(0)
    R = np.zeros((NQ, 4, 99, 99), np.float32); N = np.zeros((NQ, 4, 4, 99, 99), np.float32)      # строки U, столбцы L
    P = np.zeros((NQ, 4, 99, 99), np.float32); M = np.zeros((NQ, 4, 4, 99, 99), np.float32)      # строки L, столбцы U
    tu = np.full(99, 1, np.int32); tl = np.zeros(99, np.int32); eu = np.full(99, 4, np.int32); el = np.full(99, 4, np.int32)
    qp = quarter[0]; base = lo[0]
    for t in range(1, n - 1):
        q = quarter[t + 1]
        if roll[t + 1] or q != qp:
            X = np.float32(lo[t + 1] - base)
            for U in range(99):
                for L in range(99):
                    s = eu[U] if tu[U] > tl[L] else el[L]
                    if s < 4:
                        if q != qp:
                            R[qp, s, U, L] += X
                        if roll[t + 1]:
                            N[q, s, s, U, L] += 2
            if q != qp:
                qp = q; base = lo[t + 1]
        X = np.float32(lo[t + 1] - base); i, j = idx[t - 1], idx[t]
        if i < 0 or i == j:
            continue
        up = j > i; a, b = (i, j) if up else (j, i); gu, gl = (0, 2) if up else (1, 3); au, al = act[gu], act[gl]
        T = np.int32(t + 1) * 256
        Rq, Nq, Pq, Mq = R[q], N[q], P[q], M[q]
        if au:
            for U in range(a, b):
                r = Rq[:, U]; v = Nq[:, :, U]; to, eo = tu[U], eu[U]
                if not al:
                    _row(r, v, gu, X, to, eo, tl, el, 0, 99)
                elif up:                                       # уровни a..U пройдены раньше U, U+1..b-1 — позже
                    _row(r, v, gu, X, to, eo, tl, el, 0, U + 1); _row(r, v, gl, X, to, eo, tl, el, U + 1, b); _row(r, v, gu, X, to, eo, tl, el, b, 99)
                else:
                    _row(r, v, gu, X, to, eo, tl, el, 0, a); _row(r, v, gl, X, to, eo, tl, el, a, U); _row(r, v, gu, X, to, eo, tl, el, U, 99)
        if al:
            for L in range(a, b):
                r = Pq[:, L]; v = Mq[:, :, L]; to, eo = tl[L], el[L]
                if au:                                         # клетки с пересечённым U уже учтены
                    _row(r, v, gl, X, to, eo, tu, eu, 0, a); _row(r, v, gl, X, to, eo, tu, eu, b, 99)
                else:
                    _row(r, v, gl, X, to, eo, tu, eu, 0, 99)
        for k in range(a, b):
            w = 2 * (k if up else 99 - k)
            if au:
                tu[k] = T + w + 1; eu[k] = gu
            if al:
                tl[k] = T + w; el[k] = gl
    X = np.float32(lo[n - 1] - base)
    for U in range(99):
        for L in range(99):
            s = eu[U] if tu[U] > tl[L] else el[L]
            if s < 4:
                R[qp, s, U, L] += X
    for q in range(NQ):
        for f in range(4):
            for U in range(99):
                for L in range(99):
                    R[q, f, U, L] += P[q, f, L, U]
                    for g in range(4):
                        N[q, f, g, U, L] += M[q, f, g, L, U]
    return R, N


def act(mask):
    return np.array([e in mask for e in range(4)])


def mechanics():
    """Все содержательные механики: (маска, назначения). Исключены: пустые и с одинаковым назначением всех событий
    (постоянная позиция после первого события) — 256 = 175 содержательных + 81 вырожденных/дубли по перестановке ролей."""
    out = []
    for m in MASKS:
        for a in itertools.product((-1, 0, 1), repeat=len(m)):
            if len(set(a)) > 1:
                out.append((m, a))
    return out


def weights(m, a):
    """Веса R (4) и N (4×4) для механики."""
    w = np.zeros(4, np.float32); v = np.zeros((4, 4), np.float32)
    for e, x in zip(m, a):
        w[e] = x; v[e, e] = abs(x)
        for f, y in zip(m, a):
            if f != e:
                v[e, f] = abs(x - y)
    return w, v


def levels(x):
    """Число уровней 1..99 строго ниже x; NaN → −1."""
    return np.where(np.isfinite(x), np.clip(np.ceil(np.nan_to_num(x) - 1e-9) - 1, 0, 99), -1).astype(np.int16)


def reference(idx, lo, quarter, roll, U, L, a):
    """Эталон: последовательный автомат для одной точки. a — 4 назначения (None — не реагировать)."""
    pos = 0; g = np.zeros(NQ); s = np.zeros(NQ); n = len(idx)
    for t in range(1, n - 1):
        X = lo[t + 1]; q = quarter[t + 1]; g[quarter[t]] += pos * (X - lo[t])
        if roll[t + 1]:
            s[q] += 2 * abs(pos)
        if idx[t - 1] < 0:
            continue
        ev = []
        for k, up, dn in ((U, 0, 1), (L, 2, 3)):
            was, now = idx[t - 1] >= k, idx[t] >= k
            if was != now and a[up if now else dn] is not None:
                ev.append((k, up if now else dn, now))
        if len(ev) == 2:                                       # путь вверх: последним пересечён верхний уровень, вниз — нижний
            (k1, e1, u), (k2, e2, _) = ev
            ev = [ev[0]] if k1 == k2 or (k1 > k2) == u else [ev[1]]
        if ev:
            new = a[ev[0][1]]; s[q] += abs(new - pos); pos = new
    return g, s
