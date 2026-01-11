#include "afn.h"

// Major functions
void* Nfft4GPPrecondAFNCreate() {
   precond_afn* str = NULL;
   NFFT4GP_MALLOC(str, 1, precond_afn);
   str->_n = 0;
   str->_k = 0;
   str->_tits = 0;
   str->_titt = 0.0;
   str->_tset = 0.0;
   str->_tlogdet = 0.0;
   str->_tdvp = 0.0;
   str->_own_perm = 0;
   str->_perm = NULL;
   str->_dwork = NULL;
   str->_ldwork = 0;

   str->_fA11_solve = &Nfft4GPPrecondCholSolve;
   str->_fA11_solve_free_data = &Nfft4GPPrecondCholFree;
   str->_fA11_solve_data = NULL;

   // Triangular solves for gradient computation
   str->_fA11_solveL = NULL;
   str->_fA11_solveLT = NULL;

   str->_fA12_matvec_own_data = 0;
   str->_fA12_matvec = NULL;
   str->_fA12_matvec_free_data = NULL;
   str->_fA12_matvec_data = NULL;

   // Gradient A12 matvec
   str->_fdA12_matvec = NULL;
   str->_fdA12_matvec_data = NULL;

   // Gradient matrices for DVP
   str->_dK12 = NULL;
   str->_iL11_K12 = NULL;
   str->_dK22 = NULL;

   str->_fS_solve_own_data = 0;
   str->_fS_solve = &Nfft4GPPrecondFsaiSolve;
   str->_fS_solve_free_data = &Nfft4GPPrecondFsaiFree;
   str->_fS_solve_data = NULL;

   // FSAI triangular operations for gradient
   str->_fSG_matvec = NULL;
   str->_fSGT_matvec = NULL;
   str->_fSGT_solve = NULL;
   str->_dfSGT_matvec = NULL;

   str->_require_grad = 0;

   return (void*)str;
}

void Nfft4GPPrecondAFNFree(void* str) {
   precond_afn* pstr = (precond_afn*)str;
   if (pstr) {
      if (pstr->_own_perm) {
         NFFT4GP_FREE(pstr->_perm);
      }
      if (pstr->_fA11_solve_data != NULL) {
         if (pstr->_fA11_solve_free_data) {
            pstr->_fA11_solve_free_data(pstr->_fA11_solve_data);
         } else {
            NFFT4GP_FREE(pstr->_fA11_solve_data);
         }
      }
      if (pstr->_fA12_matvec_own_data) {
         if (pstr->_fA12_matvec_free_data) {
            pstr->_fA12_matvec_free_data(pstr->_fA12_matvec_data);
         } else {
            NFFT4GP_FREE(pstr->_fA12_matvec_data);
         }
      }
      // Free gradient A12 data (owned by AFN)
      NFFT4GP_FREE(pstr->_fdA12_matvec_data);

      // Free gradient matrices for DVP
      NFFT4GP_FREE(pstr->_dK12);
      NFFT4GP_FREE(pstr->_iL11_K12);
      NFFT4GP_FREE(pstr->_dK22);

      if (pstr->_fS_solve_own_data) {
         if (pstr->_fS_solve_free_data) {
            pstr->_fS_solve_free_data(pstr->_fS_solve_data);
         } else {
            NFFT4GP_FREE(pstr->_fS_solve_data);
         }
      }
      // Free work array
      NFFT4GP_FREE(pstr->_dwork);

      printf("AFN total setup time %fs\n", pstr->_tset);
      if (pstr->_tits > 0) {
         printf("AFN average solve time %fs\n", pstr->_titt / pstr->_tits);
      }
      if (pstr->_tlogdet > 0) {
         printf("AFN logdet/trace time %fs\n", pstr->_tlogdet);
      }
      if (pstr->_tdvp > 0) {
         printf("AFN dvp time %fs\n", pstr->_tdvp);
      }
      NFFT4GP_FREE(pstr);
   }
}

int Nfft4GPPrecondAFNSolve(void* vafn_mat, int n, NFFT4GP_DOUBLE* x, NFFT4GP_DOUBLE* rhs) {
   NFFT4GP_DOUBLE ts, te;
   ts = Nfft4GPWtime();

   pprecond_afn pafn_mat = (pprecond_afn)vafn_mat;

   int i, n2;
   NFFT4GP_DOUBLE *rp, *rp2, *y, *y2;

   n2 = pafn_mat->_n - pafn_mat->_k;
   rp = pafn_mat->_dwork;
   rp2 = rp + pafn_mat->_k;
   y = pafn_mat->_dwork + pafn_mat->_n;
   y2 = y + pafn_mat->_k;

   /* handle two extrean cases */
   if (n2 == 0) {
      /* y = A11 \ rp */
      pafn_mat->_fA11_solve(pafn_mat->_fA11_solve_data, pafn_mat->_k, x, rhs);
   } else if (pafn_mat->_k == 0) {
      /* y = rp / noise_level */
      pafn_mat->_fS_solve(pafn_mat->_fS_solve_data, n2, x, rhs);
   } else {
      /* get permuted rhs [rp;rp2] = rhs(perm) */
      for (i = 0; i < pafn_mat->_n; i++) {
         rp[i] = rhs[pafn_mat->_perm[i]];
      }

      /* y = A11 \ rp */
      pafn_mat->_fA11_solve(pafn_mat->_fA11_solve_data, pafn_mat->_k, y, rp);

      /* rp2 = rp2 - A21 * y */
      pafn_mat->_fA12_matvec(pafn_mat->_fA12_matvec_data, 'T', pafn_mat->_k, n2, -1.0, y, 1.0, rp2);

      /* y2 = precond(rp2) */
      pafn_mat->_fS_solve(pafn_mat->_fS_solve_data, n2, y2, rp2);

      /* rp = rp - A12 * y2 */
      pafn_mat->_fA12_matvec(pafn_mat->_fA12_matvec_data, 'N', pafn_mat->_k, n2, -1.0, y2, 1.0, rp);

      /* y = A11 \ rp */
      pafn_mat->_fA11_solve(pafn_mat->_fA11_solve_data, pafn_mat->_k, y, rp);

      /* reverse permutation */
      for (i = 0; i < pafn_mat->_n; i++) {
         x[pafn_mat->_perm[i]] = y[i];
      }
   }

   te = Nfft4GPWtime();
   pafn_mat->_tits++;
   pafn_mat->_titt += te - ts;
   return 0;
}

/**
 * @brief   Compute the log determinant of the AFN preconditioner.
 * @details For AFN with Cholesky A11 and FSAI Schur complement:
 *          logdet(M) = 2 * (sum(log(diag(L11))) - sum(log(diag(G))))
 *          where L11 is the Cholesky factor of A11, and G is the FSAI factor.
 */
NFFT4GP_DOUBLE Nfft4GPPrecondAFNLogdet(void* vafn_mat) {
   double ts, te;
   ts = Nfft4GPWtime();

   pprecond_afn pafn_mat = (pprecond_afn)vafn_mat;
   NFFT4GP_DOUBLE logdet = 0.0;

   int n2 = pafn_mat->_n - pafn_mat->_k;

   // Handle extreme cases
   if (n2 == 0) {
      // Only A11 (Cholesky)
      if (pafn_mat->_fA11_solve_data) {
         logdet = Nfft4GPPrecondCholLogdet(pafn_mat->_fA11_solve_data);
      }
   } else if (pafn_mat->_k == 0) {
      // Only Schur (FSAI)
      if (pafn_mat->_fS_solve_data) {
         logdet = Nfft4GPPrecondFsaiLogdet(pafn_mat->_fS_solve_data);
      }
   } else {
      // Full AFN: logdet = logdet(A11) + logdet(Schur)
      // For Cholesky: logdet(L L^T) = 2 * sum(log(diag(L)))
      // For FSAI: logdet(G^T G) = 2 * sum(log(diag(G))) but we need -logdet since G ~ S^(-1/2)

      NFFT4GP_DOUBLE logdet_A11 = 0.0;
      NFFT4GP_DOUBLE logdet_S = 0.0;

      if (pafn_mat->_fA11_solve_data) {
         logdet_A11 = Nfft4GPPrecondCholLogdet(pafn_mat->_fA11_solve_data);
      }
      if (pafn_mat->_fS_solve_data) {
         logdet_S = Nfft4GPPrecondFsaiLogdet(pafn_mat->_fS_solve_data);
      }

      // AFN preconditioner M = L_11 * L_11^T + FSAI contribution
      // The total logdet is the sum of components
      logdet = logdet_A11 + logdet_S;
   }

   te = Nfft4GPWtime();
   pafn_mat->_tlogdet += (te - ts);

   return logdet;
}

/**
 * @brief   Compute the trace of M^{-1} dM/dtheta for theta in {f, l, mu}.
 * @details For AFN preconditioner, the trace combines contributions from
 *          both the Cholesky A11 block and the FSAI Schur complement.
 *          trace(M^{-1} dM/dtheta) = trace(L11^{-1} dL11/dtheta) + trace(G^{-1} dG/dtheta)
 */
int Nfft4GPPrecondAFNTrace(void* vafn_mat, NFFT4GP_DOUBLE** tracesp) {
   double ts, te;
   ts = Nfft4GPWtime();

   pprecond_afn pafn_mat = (pprecond_afn)vafn_mat;

   if (!tracesp) {
      printf("Trace pointer cannot be NULL\n");
      return -1;
   }

   NFFT4GP_DOUBLE* traces;
   if (*tracesp == NULL) {
      NFFT4GP_CALLOC(traces, 3, NFFT4GP_DOUBLE);
   } else {
      traces = *tracesp;
      traces[0] = 0.0;
      traces[1] = 0.0;
      traces[2] = 0.0;
   }

   int n2 = pafn_mat->_n - pafn_mat->_k;

   // Handle extreme cases
   if (n2 == 0) {
      // Only A11 (Cholesky)
      if (pafn_mat->_fA11_solve_data) {
         NFFT4GP_DOUBLE* traces_A11 = traces;
         Nfft4GPPrecondCholTrace(pafn_mat->_fA11_solve_data, &traces_A11);
      }
   } else if (pafn_mat->_k == 0) {
      // Only Schur (FSAI)
      if (pafn_mat->_fS_solve_data) {
         NFFT4GP_DOUBLE* traces_S = traces;
         Nfft4GPPrecondFsaiTrace(pafn_mat->_fS_solve_data, &traces_S);
      }
   } else {
      // Full AFN: combine traces from both components
      NFFT4GP_DOUBLE* traces_A11 = NULL;
      NFFT4GP_DOUBLE* traces_S = NULL;

      if (pafn_mat->_fA11_solve_data) {
         Nfft4GPPrecondCholTrace(pafn_mat->_fA11_solve_data, &traces_A11);
      }
      if (pafn_mat->_fS_solve_data) {
         Nfft4GPPrecondFsaiTrace(pafn_mat->_fS_solve_data, &traces_S);
      }

      // Combine: traces = traces_A11 - traces_S
      // Note: FSAI trace computes trace(G^{-1}*dG)*2 = trace(M^{-1}*dM) where M=G*G^T=S^{-1}
      // This equals trace(S * d(S^{-1})) = -trace(S^{-1} * dS), so we negate.
      int i;
      for (i = 0; i < 3; i++) {
         if (traces_A11) traces[i] += traces_A11[i];
         if (traces_S) traces[i] -= traces_S[i];
      }

      NFFT4GP_FREE(traces_A11);
      NFFT4GP_FREE(traces_S);
   }

   if (*tracesp == NULL) {
      *tracesp = traces;
   }

   te = Nfft4GPWtime();
   pafn_mat->_tlogdet += (te - ts);

   return 0;
}

/**
 * @brief   Compute y{i} = M^{-1}dM(i)*x for the AFN preconditioner.
 * @details This function computes the derivative-vector product for gradient
 *          computation in the AFN preconditioner. For the full AFN case,
 *          it combines contributions from:
 *          - The Cholesky factor L11 of the A11 block
 *          - The K12 cross-term block
 *          - The FSAI factor G of the Schur complement
 */
int Nfft4GPPrecondAFNDvp(void* vafn_mat, int n, int* mask, NFFT4GP_DOUBLE* x, NFFT4GP_DOUBLE** yp) {
   double ts, te;
   ts = Nfft4GPWtime();

   pprecond_afn pafn_mat = (pprecond_afn)vafn_mat;

   int* mask_l = NULL;
   if (!mask) {
      NFFT4GP_MALLOC(mask_l, 3, int);
      mask_l[0] = 1;
      mask_l[1] = 1;
      mask_l[2] = 1;
   } else {
      mask_l = mask;
   }

   if (!yp) {
      printf("output pointer cannot be NULL\n");
      return -1;
   }

   int i;
   int n2 = pafn_mat->_n - pafn_mat->_k;
   NFFT4GP_DOUBLE* y;

   if (*yp == NULL) {
      NFFT4GP_CALLOC(y, 3 * pafn_mat->_n, NFFT4GP_DOUBLE);
   } else {
      y = *yp;
   }

   // Handle extreme cases
   if (n2 == 0) {
      // Only A11 (Cholesky) - delegate to Cholesky Dvp
      if (pafn_mat->_fA11_solve_data) {
         NFFT4GP_DOUBLE* y_A11 = y;
         Nfft4GPPrecondCholDvp(pafn_mat->_fA11_solve_data, pafn_mat->_k, mask_l, x, &y_A11);
      }
   } else if (pafn_mat->_k == 0) {
      // Only Schur (FSAI) - delegate to FSAI Dvp
      if (pafn_mat->_fS_solve_data) {
         NFFT4GP_DOUBLE* y_S = y;
         Nfft4GPPrecondFsaiDvp(pafn_mat->_fS_solve_data, n2, mask_l, x, &y_S);
      }
   } else {
      // Full AFN case.
      //
      // IMPORTANT: The preconditioner is not the kernel matrix. For the Lanczos
      // control variate we need M^{-1} dM x, where M is the AFN preconditioner.
      //
      // We follow the MATLAB/HiGP AFN derivation:
      //   M = U^T U,  U = [L11^T, L11^{-1} K12; 0, G^{-T}]
      // where L11 is the Cholesky factor of K11, and G is the FSAI factor with
      // G^T G ~ S^(-1) (S is the Schur complement).
      //
      // Step A: form w = dM x (in permuted ordering) using factor derivatives
      //         (dL11, dK12, dG), without forming dense dM.
      // Step B: return y = M^{-1} w by applying the AFN solve.

      // Check if gradient data was computed
      if (!pafn_mat->_require_grad || !pafn_mat->_dK12 || !pafn_mat->_iL11_K12 ||
          !pafn_mat->_fA12_matvec_data) {
         printf("AFN DVP: gradient matrices not computed during setup\n");
         if (!mask) NFFT4GP_FREE(mask_l);
         return -1;
      }

      int k = pafn_mat->_k;
      pprecond_chol chol_mat = (pprecond_chol)pafn_mat->_fA11_solve_data;
      pprecond_fsai fsai_mat = (pprecond_fsai)pafn_mat->_fS_solve_data;
      if (!chol_mat || !chol_mat->_chol_data || !chol_mat->_dchol_data || !fsai_mat ||
          !fsai_mat->_L_a || !fsai_mat->_dL_a) {
         printf("AFN DVP: missing factor/gradient data (chol or fsai)\n");
         if (!mask) NFFT4GP_FREE(mask_l);
         return -1;
      }

      NFFT4GP_DOUBLE* L11 = chol_mat->_chol_data;                          // k x k, lower
      NFFT4GP_DOUBLE* dL11 = chol_mat->_dchol_data;                        // 3 x k x k, lower
      NFFT4GP_DOUBLE* K12 = (NFFT4GP_DOUBLE*)pafn_mat->_fA12_matvec_data;  // k x n2
      NFFT4GP_DOUBLE* dK12 = pafn_mat->_dK12;                              // 3 x k x n2
      NFFT4GP_DOUBLE* iL11_K12 = pafn_mat->_iL11_K12;                      // k x n2

      int n2_local = pafn_mat->_n - k;
      const size_t G_nnz = (size_t)fsai_mat->_L_i[fsai_mat->_n];
      int* G_i = fsai_mat->_L_i;
      int* G_j = fsai_mat->_L_j;
      NFFT4GP_DOUBLE* G_a = fsai_mat->_L_a;
      NFFT4GP_DOUBLE* dG_a = fsai_mat->_dL_a;

      // Suppress unused variable warnings
      (void)G_a;

      // Allocate one work buffer and slice it
      NFFT4GP_DOUBLE* work = NULL;
      size_t work_size = (size_t)3 * pafn_mat->_n + (size_t)6 * k + (size_t)8 * n2_local;
      NFFT4GP_MALLOC(work, work_size, NFFT4GP_DOUBLE);
      NFFT4GP_DOUBLE* workp = work;

      NFFT4GP_DOUBLE* px = workp;
      workp += pafn_mat->_n;  // permuted x
      NFFT4GP_DOUBLE* w_perm = workp;
      workp += pafn_mat->_n;  // w = dM*x (permuted)
      NFFT4GP_DOUBLE* w_unperm = workp;
      workp += pafn_mat->_n;  // rhs for solve (unpermuted)

      NFFT4GP_DOUBLE* LKxl = workp;
      workp += k;  // L11^{-1} K12 * xl
      NFFT4GP_DOUBLE* z1u = workp;
      workp += k;  // z1u = L11^T xu + LKxl
      NFFT4GP_DOUBLE* iLT_z1u = workp;
      workp += k;  // L11^{-T} z1u
      NFFT4GP_DOUBLE* tmp_k1 = workp;
      workp += k;  // scratch (k)
      NFFT4GP_DOUBLE* tmp_k2 = workp;
      workp += k;  // scratch (k)
      NFFT4GP_DOUBLE* tmp_k3 = workp;
      workp += k;  // scratch (k)

      NFFT4GP_DOUBLE* z1l = workp;
      workp += n2_local;  // z1l = G^{-T} xl
      NFFT4GP_DOUBLE* iG_z1l = workp;
      workp += n2_local;  // G^{-1} z1l
      NFFT4GP_DOUBLE* tmp_n21 = workp;
      workp += n2_local;  // scratch (n2)
      NFFT4GP_DOUBLE* tmp_n22 = workp;
      workp += n2_local;  // scratch (n2)
      NFFT4GP_DOUBLE* tmp_n23 = workp;
      workp += n2_local;  // scratch (n2)
      NFFT4GP_DOUBLE* y1l = workp;
      workp += n2_local;  // y1l part
      NFFT4GP_DOUBLE* y2l = workp;
      workp += n2_local;  // y2l part
      NFFT4GP_DOUBLE* z2l = workp;
      workp += n2_local;  // z2l part

      // Step 1: permute x -> px = [xu; xl]
      for (i = 0; i < pafn_mat->_n; i++) {
         px[i] = x[pafn_mat->_perm[i]];
      }
      NFFT4GP_DOUBLE* xu = px;
      NFFT4GP_DOUBLE* xl = px + k;

      // Precompute common quantities (independent of gradient index)
      char transN = 'N';
      char transT = 'T';
      NFFT4GP_DOUBLE one = 1.0, zero = 0.0;
      int incx = 1;

      // LKxl = iL11_K12 * xl
      NFFT4GP_DGEMV(&transN, &k, &n2_local, &one, iL11_K12, &k, xl, &incx, &zero, LKxl, &incx);

      // z1u = L11^T * xu + LKxl
      NFFT4GP_DGEMV(&transT, &k, &k, &one, L11, &k, xu, &incx, &zero, z1u, &incx);
      for (i = 0; i < k; i++) z1u[i] += LKxl[i];

      // z1l = G^{-T} * xl
      Nfft4GPPrecondFsaiInvLT((void*)fsai_mat, n2_local, z1l, xl);

      // iLT_z1u = L11^{-T} * z1u
      NFFT4GP_MEMCPY(iLT_z1u, z1u, k, NFFT4GP_DOUBLE);
      char trans = 'T';
      int nrhs = 1;
      NFFT4GP_TRTRS(&chol_mat->_uplo, &trans, &chol_mat->_diag, &k, &nrhs, L11, &k, iLT_z1u, &k,
                    &chol_mat->_info);

      // iG_z1l = G^{-1} * z1l
      Nfft4GPPrecondFsaiInvL((void*)fsai_mat, n2_local, iG_z1l, z1l);

      // For each gradient parameter
      for (int ig = 0; ig < 3; ig++) {
         if (!mask_l[ig]) continue;

         NFFT4GP_DOUBLE* y_ig = y + (size_t)ig * pafn_mat->_n;
         NFFT4GP_DOUBLE* dL11_ig = dL11 + (size_t)ig * k * k;
         NFFT4GP_DOUBLE* dK12_ig = dK12 + (size_t)ig * k * n2_local;
         NFFT4GP_DOUBLE* dG_ig = dG_a + (size_t)ig * G_nnz;

         // ------------------------------
         // Part 1: (dU^T) * (U*x)
         // ------------------------------

         // y1u = dL11 * z1u
         NFFT4GP_DGEMV(&transN, &k, &k, &one, dL11_ig, &k, z1u, &incx, &zero, tmp_k1, &incx);

         // y1l term 1: dK12^T * (L11^{-T} z1u)
         NFFT4GP_DGEMV(&transT, &k, &n2_local, &one, dK12_ig, &k, iLT_z1u, &incx, &zero, tmp_n21,
                       &incx);

         // y1l term 2: K12^T * (L11^{-T} (dL11^T * (L11^{-T} z1u)))
         NFFT4GP_DGEMV(&transT, &k, &k, &one, dL11_ig, &k, iLT_z1u, &incx, &zero, tmp_k2, &incx);
         // tmp_k2 = L11^{-T} * tmp_k2
         NFFT4GP_TRTRS(&chol_mat->_uplo, &trans, &chol_mat->_diag, &k, &nrhs, L11, &k, tmp_k2, &k,
                       &chol_mat->_info);
         // tmp_n22 = K12^T * tmp_k2
         NFFT4GP_DGEMV(&transT, &k, &n2_local, &one, K12, &k, tmp_k2, &incx, &zero, tmp_n22, &incx);

         // y1l term 3: G^{-1} * (dG * (G^{-1} z1l))
         // tmp_n23 = dG * iG_z1l
         Nfft4GPCsrMv(G_i, G_j, dG_ig, n2_local, n2_local, 'N', 1.0, iG_z1l, 0.0, tmp_n23);
         // tmp_n23 = G^{-1} * tmp_n23
         Nfft4GPPrecondFsaiInvL((void*)fsai_mat, n2_local, tmp_n23, tmp_n23);

         // y1l = tmp_n21 - tmp_n22 - tmp_n23
         for (i = 0; i < n2_local; i++) {
            y1l[i] = tmp_n21[i] - tmp_n22[i] - tmp_n23[i];
         }

         // ------------------------------
         // Part 2: U^T * (dU*x)
         // ------------------------------

         // z2l = - G^{-T} * (dG^T * (G^{-T} xl))
         // tmp_n21 = dG^T * z1l
         Nfft4GPCsrMv(G_i, G_j, dG_ig, n2_local, n2_local, 'T', 1.0, z1l, 0.0, tmp_n21);
         // z2l = G^{-T} * tmp_n21
         Nfft4GPPrecondFsaiInvLT((void*)fsai_mat, n2_local, z2l, tmp_n21);
         for (i = 0; i < n2_local; i++) z2l[i] = -z2l[i];

         // y2u_i = dK12 * xl - dL11 * (L11^{-1} K12 * xl)
         NFFT4GP_DGEMV(&transN, &k, &n2_local, &one, dK12_ig, &k, xl, &incx, &zero, tmp_k2, &incx);
         NFFT4GP_DGEMV(&transN, &k, &k, &one, dL11_ig, &k, LKxl, &incx, &zero, tmp_k3, &incx);
         for (i = 0; i < k; i++) tmp_k2[i] -= tmp_k3[i];  // tmp_k2 now holds y2u_i

         // z2u = dL11^T * xu + L11^{-1} * y2u_i
         NFFT4GP_DGEMV(&transT, &k, &k, &one, dL11_ig, &k, xu, &incx, &zero, tmp_k3, &incx);
         // tmp_k2 = L11^{-1} * tmp_k2
         trans = 'N';
         NFFT4GP_TRTRS(&chol_mat->_uplo, &trans, &chol_mat->_diag, &k, &nrhs, L11, &k, tmp_k2, &k,
                       &chol_mat->_info);
         for (i = 0; i < k; i++) tmp_k2[i] += tmp_k3[i];  // tmp_k2 now holds z2u

         // y2u = L11 * z2u
         NFFT4GP_DGEMV(&transN, &k, &k, &one, L11, &k, tmp_k2, &incx, &zero, tmp_k3, &incx);

         // y2l = K12^T * (L11^{-T} z2u) + G^{-1} * z2l
         trans = 'T';
         NFFT4GP_TRTRS(&chol_mat->_uplo, &trans, &chol_mat->_diag, &k, &nrhs, L11, &k, tmp_k2, &k,
                       &chol_mat->_info);  // tmp_k2 = L11^{-T} z2u
         NFFT4GP_DGEMV(&transT, &k, &n2_local, &one, K12, &k, tmp_k2, &incx, &zero, tmp_n22, &incx);
         Nfft4GPPrecondFsaiInvL((void*)fsai_mat, n2_local, tmp_n23, z2l);
         for (i = 0; i < n2_local; i++) y2l[i] = tmp_n22[i] + tmp_n23[i];

         // ------------------------------
         // Assemble w = dM*x (permuted), then solve y = M^{-1} w
         // ------------------------------

         // w_u = y1u + y2u
         for (i = 0; i < k; i++) w_perm[i] = tmp_k1[i] + tmp_k3[i];
         // w_l = y1l + y2l
         for (i = 0; i < n2_local; i++) w_perm[k + i] = y1l[i] + y2l[i];

         // Unpermute rhs and apply AFN solve
         for (i = 0; i < pafn_mat->_n; i++) {
            w_unperm[pafn_mat->_perm[i]] = w_perm[i];
         }
         Nfft4GPPrecondAFNSolve(vafn_mat, pafn_mat->_n, y_ig, w_unperm);
      }

      NFFT4GP_FREE(work);
   }

   if (*yp == NULL) {
      *yp = y;
   }

   te = Nfft4GPWtime();
   pafn_mat->_tdvp += (te - ts);

   if (!mask) {
      NFFT4GP_FREE(mask_l);
   }

   return 0;
}

void* Nfft4GPPrecondAFNSetup(NFFT4GP_DOUBLE* data, int n, int ldim, int d, int max_k, int perm_opt,
                             int schur_opt, int schur_lfil, int nsamples, func_kernel fkernel,
                             void* fkernel_params, int require_grad, void* vafn_mat) {
   NFFT4GP_DOUBLE ts, te, t1, t2;
   ts = Nfft4GPWtime();

   // Suppress unused variable warning
   (void)schur_opt;

   NFFT4GP_MIN(max_k, n, max_k);

   pprecond_afn afn_mat = (pprecond_afn)vafn_mat;

   afn_mat->_n = n;

   int n2;

   /***********************
    * 1. Rank estimation
    ***********************/
   t1 = Nfft4GPWtime();

   if (max_k > 0) {
      prankest rank_str = (prankest)Nfft4GPRankestStrCreate();
      rank_str->_kernel_func = fkernel;
      rank_str->_kernel_str = fkernel_params;
      rank_str->_max_rank = max_k;
      rank_str->_nsample = nsamples;

      // first apply the scaled rank estimation
      int rank = Nfft4GPRankestNysScaled(rank_str, data, n, ldim, d);

      if (rank >= max_k) {
         printf("This problem is not low-rank, skip nonscaled rank estimation\n");
         int* perm = NULL;
         afn_mat->_k = max_k;
         if (perm_opt == 1) {
            // FPS ordering
            pordering_fps pfps = (pordering_fps)Nfft4GPOrdFpsCreate();
            pfps->_algorithm = kFpsAlgorithmParallel1;
            pfps->_build_pattern = 0;  // no pattern needed
            pfps->_tol = 0.0;
            if (Nfft4GPKernelIsAdditive(fkernel_params, NULL, NULL, NULL)) {
               pfps->_fdist = &Nfft4GPDistanceAdditiveMinWindow;
               pfps->_fdist_params = fkernel_params;
            }
            Nfft4GPSortFps((void*)pfps, data, n, ldim, d, &(afn_mat->_k), &perm);
            Nfft4GPOrdFpsFree((void*)pfps);
         } else {
            // Random ordering
            void* fprand = Nfft4GPOrdRandCreate();
            Nfft4GPSortRand(fprand, data, n, ldim, d, &(afn_mat->_k), &perm);
            Nfft4GPOrdRandFree(fprand);
         }
         afn_mat->_perm = Nfft4GPExpandPerm(perm, afn_mat->_k, n);
         n2 = n - afn_mat->_k;
         afn_mat->_own_perm = 1;
         NFFT4GP_FREE(perm);
      } else {
         afn_mat->_k = Nfft4GPRankestDefault(rank_str, data, n, ldim, d);
         if (afn_mat->_k == max_k && perm_opt == 0) {
            // Random ordering
            int* perm = NULL;
            afn_mat->_k = max_k;
            void* fprand = Nfft4GPOrdRandCreate();
            Nfft4GPSortRand(fprand, data, n, ldim, d, &(afn_mat->_k), &perm);
            Nfft4GPOrdRandFree(fprand);
            afn_mat->_perm = Nfft4GPExpandPerm(perm, afn_mat->_k, n);
            n2 = n - afn_mat->_k;
            afn_mat->_own_perm = 1;
            NFFT4GP_FREE(perm);
         } else {
            n2 = n - afn_mat->_k;
            afn_mat->_perm = Nfft4GPExpandPerm(rank_str->_perm, afn_mat->_k, n);
            afn_mat->_own_perm = 1;
         }
      }
      Nfft4GPRankestStrFree(rank_str);
   } else {
      /* In this case we skip the rank estimation
       * and use the predefined rank as the real rank value
       */
      NFFT4GP_MIN(-max_k, n, max_k);
      afn_mat->_k = max_k;
      n2 = n - max_k;

      // Use perm_opt to determine ordering
      int* perm = NULL;
      if (perm_opt == 1) {
         // FPS ordering
         pordering_fps pfps = (pordering_fps)Nfft4GPOrdFpsCreate();
         pfps->_algorithm = kFpsAlgorithmParallel1;
         pfps->_build_pattern = 0;  // no pattern needed
         pfps->_tol = 0.0;
         if (Nfft4GPKernelIsAdditive(fkernel_params, NULL, NULL, NULL)) {
            pfps->_fdist = &Nfft4GPDistanceAdditiveMinWindow;
            pfps->_fdist_params = fkernel_params;
         }
         Nfft4GPSortFps((void*)pfps, data, n, ldim, d, &(afn_mat->_k), &perm);
         Nfft4GPOrdFpsFree((void*)pfps);
         afn_mat->_perm = Nfft4GPExpandPerm(perm, afn_mat->_k, n);
         NFFT4GP_FREE(perm);
      } else {
         // Identity ordering (original behavior)
         afn_mat->_perm = Nfft4GPExpandPerm(NULL, 0, n);
      }
      afn_mat->_own_perm = 1;
   }

   t2 = Nfft4GPWtime();
   printf("---------------------------------------------------\n");
   printf("Rank estimation time: %fs wih rank %d \n", t2 - t1, afn_mat->_k);
   printf("---------------------------------------------------\n");

   /*****************************
    * 1.5. Optional Schur ordering (additive kernels)
    *****************************/
   // The FSAI sparsity pattern builders assume a lower-triangular pattern where
   // each row i only connects to indices < i. For additive kernels (and for
   // arbitrary input ordering), leaving the Schur block points in the original
   // index order can severely degrade the quality of the FSAI approximation.
   //
   // Reorder the Schur block points using FPS w.r.t. the additive kernel metric
   // so each point has meaningful neighbors among earlier points.
   if (afn_mat->_k > 0 && afn_mat->_k < n &&
       Nfft4GPKernelIsAdditive(fkernel_params, NULL, NULL, NULL)) {
      int n2_order = n - afn_mat->_k;
      if (n2_order > 1) {
         NFFT4GP_DOUBLE* data2_order =
             Nfft4GPSubData(data, n, ldim, d, afn_mat->_perm + afn_mat->_k, n2_order);
         int* perm2 = NULL;
         int k2 = n2_order;

         pordering_fps pfps2 = (pordering_fps)Nfft4GPOrdFpsCreate();
         pfps2->_algorithm = kFpsAlgorithmParallel1;
         pfps2->_build_pattern = 0;  // no pattern needed
         pfps2->_tol = 0.0;
         pfps2->_fdist = &Nfft4GPDistanceAdditiveMinWindow;
         pfps2->_fdist_params = fkernel_params;
         Nfft4GPSortFps((void*)pfps2, data2_order, n2_order, n2_order, d, &k2, &perm2);
         Nfft4GPOrdFpsFree((void*)pfps2);

         if (perm2 && k2 == n2_order) {
            int i;
            int* tmp_perm2 = NULL;
            NFFT4GP_MALLOC(tmp_perm2, n2_order, int);
            for (i = 0; i < n2_order; i++) {
               tmp_perm2[i] = afn_mat->_perm[afn_mat->_k + perm2[i]];
            }
            NFFT4GP_MEMCPY(afn_mat->_perm + afn_mat->_k, tmp_perm2, n2_order, int);
            NFFT4GP_FREE(tmp_perm2);
         }

         NFFT4GP_FREE(perm2);
         NFFT4GP_FREE(data2_order);
      }
   }

   /*****************************
    * 2. Build preconditioner
    *****************************/

   t1 = Nfft4GPWtime();
   afn_mat->_require_grad = require_grad;

   if (afn_mat->_k == 0) {
      // Only Schur complement preconditioner (FSAI)
      void* fsai_precond = Nfft4GPPrecondFsaiCreate();
      Nfft4GPPrecondFsaiSetLfil(fsai_precond, schur_lfil);
      Nfft4GPPrecondFsaiSetupWithKernel(data, n, ldim, d, fkernel, fkernel_params, require_grad,
                                        fsai_precond);

      afn_mat->_fS_solve = &Nfft4GPPrecondFsaiSolve;
      afn_mat->_fS_solve_free_data = &Nfft4GPPrecondFsaiFree;
      afn_mat->_fS_solve_data = fsai_precond;
      afn_mat->_fS_solve_own_data = 1;
   } else if (afn_mat->_k == n) {
      // Only A11 preconditioner (Cholesky)
      void* chol_precond = Nfft4GPPrecondCholCreate();
      Nfft4GPPrecondCholSetupWithKernel(data, n, ldim, d, fkernel, fkernel_params, require_grad,
                                        chol_precond);

      afn_mat->_fA11_solve = &Nfft4GPPrecondCholSolve;
      afn_mat->_fA11_solve_free_data = &Nfft4GPPrecondCholFree;
      afn_mat->_fA11_solve_data = chol_precond;
   } else {
      // Full AFN: Cholesky for A11 + FSAI for Schur complement

      // Build A11 Cholesky
      NFFT4GP_DOUBLE* data1 = Nfft4GPSubData(data, n, ldim, d, afn_mat->_perm, afn_mat->_k);

      void* chol_precond = Nfft4GPPrecondCholCreate();
      Nfft4GPPrecondCholSetupWithKernel(data1, afn_mat->_k, afn_mat->_k, d, fkernel, fkernel_params,
                                        require_grad, chol_precond);

      afn_mat->_fA11_solve = &Nfft4GPPrecondCholSolve;
      afn_mat->_fA11_solve_free_data = &Nfft4GPPrecondCholFree;
      afn_mat->_fA11_solve_data = chol_precond;

      NFFT4GP_FREE(data1);

      // Build A12 for matvec
      NFFT4GP_DOUBLE* A12 = NULL;
      fkernel(fkernel_params, data, n, ldim, d, afn_mat->_perm, afn_mat->_k,
              afn_mat->_perm + afn_mat->_k, n2, &A12, NULL);

      afn_mat->_fA12_matvec_data = (void*)A12;
      afn_mat->_fA12_matvec = &Nfft4GPDenseMatGemv;
      afn_mat->_fA12_matvec_own_data = 1;

      // Build Schur complement FSAI
      // Get the Schur part of data
      NFFT4GP_DOUBLE* data2 = Nfft4GPSubData(data, n, ldim, d, afn_mat->_perm + afn_mat->_k, n2);

      // Build K12 and apply L11^{-1}
      NFFT4GP_DOUBLE* K12 = NULL;
      fkernel(fkernel_params, data, n, ldim, d, afn_mat->_perm, afn_mat->_k,
              afn_mat->_perm + afn_mat->_k, n2, &K12, NULL);

      pprecond_chol chol_mat = (pprecond_chol)afn_mat->_fA11_solve_data;
      char transn = 'N';
      int nknowns = afn_mat->_k;
      int nrhs = n2;
      NFFT4GP_TRTRS(&chol_mat->_uplo, &transn, &chol_mat->_diag, &nknowns, &nrhs,
                    chol_mat->_chol_data, &nknowns, K12, &nknowns, &chol_mat->_info);

      // K12 now contains V12 = L11^{-1} * K12 (size k x n2)
      // For FSAI, we'll compute Schur complement elements on-demand: S(i,j) = K(i,j) - V12[:,i]' *
      // V12[:,j]

      // Build KNN pattern for FSAI sparsity.
      pnfft4gp_kernel pkernel_local = (pnfft4gp_kernel)fkernel_params;
      NFFT4GP_DOUBLE f_val = pkernel_local->_params[0];
      NFFT4GP_DOUBLE noise_val = pkernel_local->_noise_level;
      // For additive kernels, select neighbors using the additive-kernel window structure
      // (and current lengthscale) and optionally densify by nwindows.
      int *A_i = NULL, *A_j = NULL;
      int* add_windows = NULL;
      int add_nwindows = 0, add_dwindows = 0;
      int schur_lfil_eff = schur_lfil;
      if (schur_lfil_eff < 1) schur_lfil_eff = 1;
      if (schur_lfil_eff > n2) schur_lfil_eff = n2;
      int is_additive =
          Nfft4GPKernelIsAdditive(fkernel_params, &add_windows, &add_nwindows, &add_dwindows);
      if (is_additive) {
         int schur_lfil_window = schur_lfil_eff;
         // Interpret schur_lfil as a per-window neighbor budget.
         if (add_nwindows > 1 && schur_lfil_window > 1) {
            schur_lfil_eff = 1 + add_nwindows * (schur_lfil_window - 1);
         }
         if (schur_lfil_eff > n2) schur_lfil_eff = n2;

         // Additive KNN pattern (total lfil = schur_lfil_eff).
         Nfft4GPDistanceAdditiveKnn(data2, n2, n2, d, add_windows, add_nwindows, add_dwindows,
                                    pkernel_local->_params[1], schur_lfil_eff, &A_i, &A_j);
      } else {
         Nfft4GPDistanceEuclidKnn(data2, n2, n2, d, schur_lfil_eff, &A_i, &A_j);
      }

      // For gradient computation, we need K22 explicitly; for non-gradient, we use on-demand Schur
      NFFT4GP_DOUBLE* K22 = NULL;
      NFFT4GP_DOUBLE* dS22 = NULL;  // Schur complement gradients (3 * n2 * n2)
      if (require_grad) {
         // Build K22 and compute Schur complement: K22 - V12' * V12
         fkernel(fkernel_params, data, n, ldim, d, afn_mat->_perm + afn_mat->_k, n2,
                 afn_mat->_perm + afn_mat->_k, n2, &K22, NULL);

         // Compute S22 = K22 - V12' * V12 (V12 is stored in K12 after TRTRS)
         char transt = 'T';
         NFFT4GP_DOUBLE mone = -1.0, one = 1.0;
         NFFT4GP_DGEMM(&transt, &transn, &n2, &n2, &afn_mat->_k, &mone, K12, &afn_mat->_k, K12,
                       &afn_mat->_k, &one, K22, &n2);

         // Add noise*f^2 to diagonal (kernel doesn't add noise when perm arrays passed)
         NFFT4GP_DOUBLE noise_diag = noise_val * f_val * f_val;
         for (int i = 0; i < n2; i++) {
            K22[i * n2 + i] += noise_diag;
         }

         // Rebuild K12 (original, unmodified by TRTRS)
         NFFT4GP_DOUBLE* K12_orig = NULL;
         fkernel(fkernel_params, data, n, ldim, d, afn_mat->_perm, afn_mat->_k,
                 afn_mat->_perm + afn_mat->_k, n2, &K12_orig, NULL);

         // Allocate and compute iL11_K12 = L11^{-1} * K12
         NFFT4GP_MALLOC(afn_mat->_iL11_K12, (size_t)afn_mat->_k * n2, NFFT4GP_DOUBLE);
         NFFT4GP_MEMCPY(afn_mat->_iL11_K12, K12_orig, (size_t)afn_mat->_k * n2, NFFT4GP_DOUBLE);
         NFFT4GP_FREE(K12_orig);

         char trans_n = 'N';
         int k_size = afn_mat->_k;
         NFFT4GP_TRTRS(&chol_mat->_uplo, &trans_n, &chol_mat->_diag, &k_size, &n2,
                       chol_mat->_chol_data, &k_size, afn_mat->_iL11_K12, &k_size,
                       &chol_mat->_info);

         // Compute dK12 (gradient of K12 w.r.t. kernel parameters)
         fkernel(fkernel_params, data, n, ldim, d, afn_mat->_perm, afn_mat->_k,
                 afn_mat->_perm + afn_mat->_k, n2, NULL, &afn_mat->_dK12);

         // Compute dK22 (gradient of K22 w.r.t. kernel parameters)
         NFFT4GP_DOUBLE* dK22 = NULL;
         fkernel(fkernel_params, data, n, ldim, d, afn_mat->_perm + afn_mat->_k, n2,
                 afn_mat->_perm + afn_mat->_k, n2, NULL, &dK22);

         // Allocate dS22 = 3 * n2 * n2 gradient matrices
         NFFT4GP_CALLOC(dS22, (size_t)3 * n2 * n2, NFFT4GP_DOUBLE);

         // For each gradient parameter, compute:
         // dS22[ig] = dK22[ig] + d(noise)*I - d(iL11_K12)^T * iL11_K12 - iL11_K12^T * d(iL11_K12)
         NFFT4GP_DOUBLE* d_iL11_K12 = NULL;
         NFFT4GP_MALLOC(d_iL11_K12, (size_t)afn_mat->_k * n2, NFFT4GP_DOUBLE);
         NFFT4GP_DOUBLE* temp_k_n2 = NULL;
         NFFT4GP_MALLOC(temp_k_n2, (size_t)afn_mat->_k * n2, NFFT4GP_DOUBLE);

         for (int ig = 0; ig < 3; ig++) {
            NFFT4GP_DOUBLE* dS22_ig = dS22 + (size_t)ig * n2 * n2;
            NFFT4GP_DOUBLE* dK22_ig = dK22 + (size_t)ig * n2 * n2;
            NFFT4GP_DOUBLE* dK12_ig = afn_mat->_dK12 + (size_t)ig * afn_mat->_k * n2;
            NFFT4GP_DOUBLE* dL11_ig =
                chol_mat->_dchol_data + (size_t)ig * afn_mat->_k * afn_mat->_k;

            // Start with dS22 = dK22
            // Note: Kernel does NOT include noise gradient when perm arrays are passed
            NFFT4GP_MEMCPY(dS22_ig, dK22_ig, (size_t)n2 * n2, NFFT4GP_DOUBLE);

            // Add noise gradient to diagonal
            // d(noise*f^2)/df = 2*f*noise, d(noise*f^2)/dl = 0, d(noise*f^2)/dnoise = f^2
            if (ig == 0)  // df derivative
            {
               NFFT4GP_DOUBLE d_noise_df = 2.0 * f_val * noise_val;
               for (int i = 0; i < n2; i++) dS22_ig[i * n2 + i] += d_noise_df;
            } else if (ig == 2)  // dnoise derivative
            {
               NFFT4GP_DOUBLE d_noise_dnoise = f_val * f_val;
               for (int i = 0; i < n2; i++) dS22_ig[i * n2 + i] += d_noise_dnoise;
            }

            // Compute d(iL11_K12) = L11^{-1} * dK12 - L11^{-1} * dL11 * iL11_K12
            // Part 1: L11^{-1} * dK12
            NFFT4GP_MEMCPY(d_iL11_K12, dK12_ig, (size_t)afn_mat->_k * n2, NFFT4GP_DOUBLE);
            NFFT4GP_TRTRS(&chol_mat->_uplo, &trans_n, &chol_mat->_diag, &k_size, &n2,
                          chol_mat->_chol_data, &k_size, d_iL11_K12, &k_size, &chol_mat->_info);

            // Part 2: -L11^{-1} * dL11 * iL11_K12
            // temp = dL11 * iL11_K12
            char trans_N = 'N';
            NFFT4GP_DOUBLE m_one = -1.0, zero = 0.0, p_one = 1.0;
            NFFT4GP_DGEMM(&trans_N, &trans_N, &k_size, &n2, &k_size, &p_one, dL11_ig, &k_size,
                          afn_mat->_iL11_K12, &k_size, &zero, temp_k_n2, &k_size);
            // temp = L11^{-1} * temp
            NFFT4GP_TRTRS(&chol_mat->_uplo, &trans_n, &chol_mat->_diag, &k_size, &n2,
                          chol_mat->_chol_data, &k_size, temp_k_n2, &k_size, &chol_mat->_info);
            // d_iL11_K12 -= temp
            for (int idx = 0; idx < afn_mat->_k * n2; idx++) d_iL11_K12[idx] -= temp_k_n2[idx];

            // dS22 -= d(iL11_K12)^T * iL11_K12 + iL11_K12^T * d(iL11_K12)
            char trans_T = 'T';
            // dS22 -= d_iL11_K12^T * iL11_K12
            NFFT4GP_DGEMM(&trans_T, &trans_N, &n2, &n2, &k_size, &m_one, d_iL11_K12, &k_size,
                          afn_mat->_iL11_K12, &k_size, &p_one, dS22_ig, &n2);
            // dS22 -= iL11_K12^T * d_iL11_K12
            NFFT4GP_DGEMM(&trans_T, &trans_N, &n2, &n2, &k_size, &m_one, afn_mat->_iL11_K12,
                          &k_size, d_iL11_K12, &k_size, &p_one, dS22_ig, &n2);
         }

         NFFT4GP_FREE(d_iL11_K12);
         NFFT4GP_FREE(temp_k_n2);

         // Add noise gradient to dK22 diagonal for DVP
         // (kernel doesn't include noise when perm arrays are passed)
         // d(noise*f^2)/df = 2*f*noise, d(noise*f^2)/dl = 0, d(noise*f^2)/dnoise = f^2
         NFFT4GP_DOUBLE* dK22_f = dK22;                            // ig=0
         NFFT4GP_DOUBLE* dK22_noise = dK22 + (size_t)2 * n2 * n2;  // ig=2
         NFFT4GP_DOUBLE d_noise_df = 2.0 * f_val * noise_val;
         NFFT4GP_DOUBLE d_noise_dnoise = f_val * f_val;
         for (int i = 0; i < n2; i++) {
            dK22_f[i * n2 + i] += d_noise_df;
            dK22_noise[i * n2 + i] += d_noise_dnoise;
         }

         // Store dK22 for DVP (derivative of original K22 with noise included)
         afn_mat->_dK22 = dK22;  // Don't free dK22!
      }

      // Setup FSAI for Schur complement
      void* fsai_precond = Nfft4GPPrecondFsaiCreate();
      Nfft4GPPrecondFsaiSetLfil(fsai_precond, schur_lfil_eff);

      if (require_grad) {
         // Use dense matrix method (K22 was formed above)
         Nfft4GPPrecondFsaiSetupWithDenseMatrix(A_i, A_j, K22, n2, require_grad, dS22,
                                                fsai_precond);
         // Free dS22 - FSAI has extracted what it needs, we keep dK22 for DVP
         NFFT4GP_FREE(dS22);
         NFFT4GP_FREE(K22);
      } else {
         // Use on-demand Schur complement method (no K22 formed)
         // K12 contains V12 = L11^{-1} * K12 after the TRTRS above
         Nfft4GPPrecondFsaiSetupWithSchur(A_i, A_j, data2, n2, n2, d, K12, afn_mat->_k, fkernel,
                                          fkernel_params, require_grad, fsai_precond);
      }

      afn_mat->_fS_solve = &Nfft4GPPrecondFsaiSolve;
      afn_mat->_fS_solve_free_data = &Nfft4GPPrecondFsaiFree;
      afn_mat->_fS_solve_data = fsai_precond;
      afn_mat->_fS_solve_own_data = 1;

      // Cleanup
      NFFT4GP_FREE(K12);
      NFFT4GP_FREE(data2);
   }

   t2 = Nfft4GPWtime();

   printf("---------------------------------------------------\n");
   printf("AFN Preconditioner (Exclude rankest) time: %fs\n", t2 - t1);
   printf("---------------------------------------------------\n");

   /* create working buffer */
   NFFT4GP_CALLOC(afn_mat->_dwork, 4 * (size_t)n, NFFT4GP_DOUBLE);

   te = Nfft4GPWtime();
   afn_mat->_tset = te - ts;

   return (void*)afn_mat;
}
