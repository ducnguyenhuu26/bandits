# Implementation contract

## Problem and data boundary

N independent arms, unknown fixed means in [0,1], reward Bernoulli(mu_i). Synthetic means are drawn once per instance from F. The runner alone knows means, max mean, labels, future reward streams, stop budget and evaluation checkpoints. Policy receives N, a private random stream, and its past actions and rewards. Only the explicitly named known_F reference receives distribution information. Main scope 1 <= T <= N. Check the policy after every individual pull, including mid-promotion. No horizon-dependent scheduling, no charging a batch as one pull, no free validation pulls. Return an observed active id.

## State and elimination

m=1,2,4,... denotes total observations per arm at a completed level. Track id, successes w, count, active status, row arrival order. Use a sparse ordered map of success count to FIFO deque of ids with tracked occupancy. Use an unseen random permutation without replacement for our discovery. At promotion pop the oldest id from the highest bin, then remove the oldest remaining id from the lowest bin, even if the two bins coincide. Mark that loser discarded permanently. Commit m additional pulls to the winner and enter row 2m. During commitment keep the partially sampled arm active and eligible with its actual count. Never form a pair across rows. Only one commitment can be pending. All levels use exact integral scores. Maintain an active candidate view and avoid scanning all N on every pull. The maximum in each row suffices for both posterior readouts. Recommendation must be pure, with deterministic ties by smallest id among maxima (maintain a min-id index, or use the oldest in the maximal bin within a row, then smallest id across row representatives; document and test one convention).

## Learned survival estimates

Let n be total discoveries, X the number of first-pull successes. A perfect arm has w=m. For every m maintain B[m] = completed promotions STARTING perfect in row m and A[2m] = the subset of those promotions finishing with w=2m. These counters are cumulative, not current occupancies. Distinguish them from p[m], all completed promotions from m. At a discovery observe one reward, insert the arm at m=1 and update n,X. Then snapshot, lazily for all relevant levels:

    sHat[1] = (X + 0.5)/(n + 1)
    rho[m] = (A[2*m]+0.5)/(B[m]+1)
    sHat[2*m] = sHat[m] * rho[m]

This is an estimate of s_m = E_F[mu^m]. No observations gives rho=0.5. Do not use the fraction of perfect arms currently in a row. The product exploits conditional survival of a perfect arm. It is not a finite-sample unbiasedness claim. For any adaptive method including ablations, never use hidden F. Accumulate products in log space for deep rows if needed.

## Online scheduler

Use m itself, not the level index, in powers. Main lambda=1, gamma=2/3, eta=9/8. Freeze sHat until the next discovery. Visit rows in increasing order once per sweep:

    raw[m] = floor(min(n/(3*m), n*sHat[m] + lambda*n^gamma/m^eta))
    incoming = n if m==1 else p[m/2]       # live cumulative total
    target = max(p[m], min(raw[m], incoming // 2))
    repeat target-p[m] times:
        start and complete the promotion defined above
        p[m] += 1
        if w_before == m:
            B[m] += 1
            A[2*m] += (w_after == 2*m)

Scan through all m with 3m<=n, including rows reached during this sweep. A deficit of zero in one row does not end the sweep. Compute the cap by integer division, and handle rounding of the non-integer term consistently. Do not retrospectively erase promotions when estimates fall. When the sweep ends, discover one fresh arm and repeat. If interrupted after any pull, recommend immediately, and resume at the same place if queried for more. Commit all state changes caused by the last observed pull before readout. Do not initiate a new discard until the next pull is requested.

## Readout

Known Beta(a,b) diagnostic: (w+a)/(count+a+b). Main native unknown-F recommendation uses empirical Bayes. Use the most recent discovery snapshot (so it never reads future outcomes). Let u=sHat[1], v=sHat[2]-u^2. If B[1]==0 or v<=0 or u is outside (0,1), fall back to Beta(1,1). Else kappa=clip(u*(1-u)/v-1,0.001,10000), a=u*kappa, b=(1-u)*kappa. Record fallback and clipping rates. Score every eligible arm by (w+a)/(count+a+b), including a partial winner. The score is an approximation for general F. Use the same readout estimator in fixed-allocation and known-moment allocation ablations to isolate allocation. Keep a separate fully known Beta reference for theory checks.

## Hand-verifiable trace

Take discovery ids 0,1,2,... with first observations 1,0,1,0,1,0. Give arm 0 a second success, arm 2 a second failure and arm 0 two more observations 0,1. Pull ids through t=10 must be [0,1,2,0,3,4,5,2,0,0]. At t=4 discard 1. At t=8 discard 3. At t=9 discard 2. Snapshot n=6 gives sHat1=1/2, rho1=3/4, sHat2=3/8. At t=9 winner 0 is active at (count=3,w=2), B[2]=0. At t=10 it reaches (4,3), p[1]=2, p[2]=1, B[1]=2, A[2]=1, B[2]=1, A[4]=0. Row 1 contains 4,5. Check separately a nonperfect promotion that must not change B or A.
