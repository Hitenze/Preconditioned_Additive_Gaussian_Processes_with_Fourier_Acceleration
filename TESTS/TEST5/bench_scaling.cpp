/**
 * @file bench_scaling.cpp
 * @brief Benchmark matvec + derivative matvec scaling for referee response
 *
 * Focus: Per-iteration cost comparison (not setup time)
 * - Dense: matvec + 3 derivative matvecs
 * - NFFT: matvec + 3 derivative matvecs
 * - AFN: trace + logdet computation
 *
 * Usage: ./bench_scaling.ex <n> <nwindows> <dwindow> <rank> <lfil> [threads]
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "nfft4gp_headers.h"

int main(int argc, char** argv) {
   int n, nwindows, dwindow, rank, lfil;
   int d;
   int nreps = 10;  // repetitions for averaging

   if (argc < 6 || argc > 7) {
      printf("Usage: %s <n> <nwindows> <dwindow> <rank> <lfil> [threads]\n", argv[0]);
      return 1;
   }

   n = atoi(argv[1]);
   nwindows = atoi(argv[2]);
   dwindow = atoi(argv[3]);
   rank = atoi(argv[4]);
   lfil = atoi(argv[5]);
   d = nwindows * dwindow;

   if (argc == 7) {
#ifdef NFFT4GP_USING_OPENMP
      omp_set_num_threads(atoi(argv[6]));
      printf("Using %d OpenMP threads\n", atoi(argv[6]));
#endif
   }

   printf("=== Scaling Benchmark ===\n");
   printf("n=%d, nwindows=%d, dwindow=%d (d=%d), rank=%d, lfil=%d\n", n, nwindows, dwindow, d, rank,
          lfil);

   srand(12345);

   // Generate data X in [0, 0.25]^d
   NFFT4GP_DOUBLE* X = (NFFT4GP_DOUBLE*)malloc(sizeof(NFFT4GP_DOUBLE) * n * d);
   for (int j = 0; j < d; j++)
      for (int i = 0; i < n; i++) X[(size_t)j * n + i] = 0.25 * ((NFFT4GP_DOUBLE)rand() / RAND_MAX);

   // Create windows
   int* windows = (int*)malloc(sizeof(int) * nwindows * dwindow);
   for (int j = 0; j < dwindow; j++)
      for (int i = 0; i < nwindows; i++) windows[j * nwindows + i] = i * dwindow + j;

   // Kernel parameters
   NFFT4GP_DOUBLE f = 1.0, l = 0.5, mu = 0.01;

   // Test vectors
   NFFT4GP_DOUBLE* x_vec = (NFFT4GP_DOUBLE*)malloc(sizeof(NFFT4GP_DOUBLE) * n);
   NFFT4GP_DOUBLE* y_vec = (NFFT4GP_DOUBLE*)malloc(sizeof(NFFT4GP_DOUBLE) * n);
   NFFT4GP_DOUBLE* y_grad =
       (NFFT4GP_DOUBLE*)malloc(sizeof(NFFT4GP_DOUBLE) * 3 * n);  // 3 gradient outputs
   for (int i = 0; i < n; i++) x_vec[i] = (NFFT4GP_DOUBLE)rand() / RAND_MAX;

   double t_start, t_end;

   // Results
   double time_dense_matvec, time_dense_dmatvec;
   double time_nfft_matvec, time_nfft_dmatvec;
   double time_afn_solve, time_afn_trace, time_afn_logdet;

   // =========================================================================
   // Dense kernel: matvec + derivative matvec
   // =========================================================================
   printf("\n=== Dense Kernel ===\n");

   // Setup dense kernel (with gradients)
   pnfft4gp_kernel kparams_dense = (pnfft4gp_kernel)Nfft4GPKernelAdditiveKernelParamCreate(
       X, n, n, d, windows, nwindows, dwindow, &Nfft4GPKernelGaussianKernel);
   kparams_dense->_params[0] = f;
   kparams_dense->_params[1] = l;
   kparams_dense->_noise_level = mu;

   NFFT4GP_DOUBLE* K_dense = NULL;
   NFFT4GP_DOUBLE* dK_dense = NULL;  // 3 * n * n for f, l, noise gradients
   Nfft4GPKernelAdditiveKernel(kparams_dense, X, n, n, d, NULL, 0, NULL, 0, &K_dense, &dK_dense);

   // Dense matvec: K * x
   t_start = Nfft4GPWtime();
   for (int rep = 0; rep < nreps; rep++) Nfft4GPDenseMatSymv(K_dense, n, 1.0, x_vec, 0.0, y_vec);
   t_end = Nfft4GPWtime();
   time_dense_matvec = (t_end - t_start) / nreps;

   // Dense derivative matvec: computes all 3 gradient matvecs at once
   // Output: y_grad[0:n] = dK/df * x, y_grad[n:2n] = dK/dl * x, y_grad[2n:3n] = dK/dnoise * x
   t_start = Nfft4GPWtime();
   for (int rep = 0; rep < nreps; rep++) {
      Nfft4GPDenseGradMatSymv(dK_dense, n, 1.0, x_vec, 0.0, y_grad);
   }
   t_end = Nfft4GPWtime();
   time_dense_dmatvec = (t_end - t_start) / nreps;

   printf("  matvec (K*x):           %.6f s\n", time_dense_matvec);
   printf("  dmatvec (3 gradients):  %.6f s\n", time_dense_dmatvec);
   printf("  Total per iteration:    %.6f s\n", time_dense_matvec + time_dense_dmatvec);

   // =========================================================================
   // NFFT kernel: matvec + derivative matvec
   // =========================================================================
   printf("\n=== NFFT Kernel ===\n");

   // Setup NFFT kernel (with gradients)
   pnfft4gp_kernel kparams_nfft = (pnfft4gp_kernel)Nfft4GPNFFTAdditiveKernelParamCreate(
       X, n, n, d, windows, nwindows, dwindow);
   kparams_nfft->_params[0] = f;
   kparams_nfft->_params[1] = l;
   kparams_nfft->_noise_level = mu;

   NFFT4GP_DOUBLE* K_nfft = NULL;
   NFFT4GP_DOUBLE* dK_nfft = NULL;
   Nfft4GPNFFTAdditiveKernelGaussianKernel(kparams_nfft, X, n, n, d, NULL, 0, NULL, 0, &K_nfft,
                                           &dK_nfft);

   // NFFT matvec: K * x
   t_start = Nfft4GPWtime();
   for (int rep = 0; rep < nreps; rep++)
      Nfft4GPAdditiveNFFTMatSymv(kparams_nfft, n, 1.0, x_vec, 0.0, y_vec);
   t_end = Nfft4GPWtime();
   time_nfft_matvec = (t_end - t_start) / nreps;

   // NFFT derivative matvec: computes all 3 gradient matvecs at once
   t_start = Nfft4GPWtime();
   for (int rep = 0; rep < nreps; rep++) {
      Nfft4GPAdditiveNFFTGradMatSymv(kparams_nfft, n, 1.0, x_vec, 0.0, y_grad);
   }
   t_end = Nfft4GPWtime();
   time_nfft_dmatvec = (t_end - t_start) / nreps;

   printf("  matvec (K*x):           %.6f s\n", time_nfft_matvec);
   printf("  dmatvec (3 gradients):  %.6f s\n", time_nfft_dmatvec);
   printf("  Total per iteration:    %.6f s\n", time_nfft_matvec + time_nfft_dmatvec);

   // =========================================================================
   // AFN: trace + logdet (requires gradient setup)
   // =========================================================================
   printf("\n=== AFN Preconditioner ===\n");

   // Setup AFN with gradient support for trace computation
   void* afn = Nfft4GPPrecondAFNCreate();
   printf("Setting up AFN (this includes O(n^2) KNN - not benchmarked)...\n");
   Nfft4GPPrecondAFNSetup(X, n, n, d, -rank, 1, 1, lfil, -1, &Nfft4GPKernelAdditiveKernel,
                          kparams_dense, 1, afn);  // require_grad=1

   // Solve (M^{-1} * x) - preconditioner apply
   NFFT4GP_DOUBLE* z_vec = (NFFT4GP_DOUBLE*)malloc(sizeof(NFFT4GP_DOUBLE) * n);
   t_start = Nfft4GPWtime();
   for (int rep = 0; rep < nreps; rep++) {
      Nfft4GPPrecondAFNSolve(afn, n, z_vec, x_vec);
   }
   t_end = Nfft4GPWtime();
   time_afn_solve = (t_end - t_start) / nreps;

   // Logdet
   t_start = Nfft4GPWtime();
   for (int rep = 0; rep < nreps; rep++) {
      NFFT4GP_DOUBLE logdet = Nfft4GPPrecondAFNLogdet(afn);
      (void)logdet;
   }
   t_end = Nfft4GPWtime();
   time_afn_logdet = (t_end - t_start) / nreps;

   // Trace (3 gradient parameters)
   t_start = Nfft4GPWtime();
   for (int rep = 0; rep < nreps; rep++) {
      NFFT4GP_DOUBLE* traces = NULL;
      Nfft4GPPrecondAFNTrace(afn, &traces);
      if (traces) free(traces);
   }
   t_end = Nfft4GPWtime();
   time_afn_trace = (t_end - t_start) / nreps;

   printf("  solve (M^-1 * x):       %.6f s\n", time_afn_solve);
   printf("  logdet:                 %.6f s\n", time_afn_logdet);
   printf("  trace (3 gradients):    %.6f s\n", time_afn_trace);
   printf("  Total:                  %.6f s\n", time_afn_solve + time_afn_logdet + time_afn_trace);

   // =========================================================================
   // Summary Table
   // =========================================================================
   printf("\n");
   printf("================================================================================\n");
   printf("                        SCALING BENCHMARK SUMMARY\n");
   printf("================================================================================\n");
   printf("n = %d, d = %d (nwindows=%d, dwindow=%d), rank=%d, lfil=%d\n\n", n, d, nwindows, dwindow,
          rank, lfil);

   printf("| Component                    | Dense (s)  | NFFT (s)   | Speedup    |\n");
   printf("|------------------------------|------------|------------|------------|\n");
   printf("| matvec (K*x)                 | %10.6f | %10.6f | %10.2fx |\n", time_dense_matvec,
          time_nfft_matvec, time_dense_matvec / time_nfft_matvec);
   printf("| dmatvec (3 gradients)        | %10.6f | %10.6f | %10.2fx |\n", time_dense_dmatvec,
          time_nfft_dmatvec, time_dense_dmatvec / time_nfft_dmatvec);
   printf("| Total matvec+dmatvec         | %10.6f | %10.6f | %10.2fx |\n",
          time_dense_matvec + time_dense_dmatvec, time_nfft_matvec + time_nfft_dmatvec,
          (time_dense_matvec + time_dense_dmatvec) / (time_nfft_matvec + time_nfft_dmatvec));
   printf("================================================================================\n");
   printf("\n");
   printf("| AFN Component                | Time (s)   |\n");
   printf("|------------------------------|------------|\n");
   printf("| solve (M^-1 * x)             | %10.6f |\n", time_afn_solve);
   printf("| logdet                       | %10.6f |\n", time_afn_logdet);
   printf("| trace (3 gradients)          | %10.6f |\n", time_afn_trace);
   printf("| Total                        | %10.6f |\n",
          time_afn_solve + time_afn_logdet + time_afn_trace);
   printf("================================================================================\n");

   // Save to CSV
   FILE* fp = fopen("scaling.csv", "a");
   if (fp) {
      fseek(fp, 0, SEEK_END);
      if (ftell(fp) == 0) {
         fprintf(fp,
                 "n,dense_matvec,dense_dmatvec,nfft_matvec,nfft_dmatvec,afn_solve,afn_logdet,afn_"
                 "trace\n");
      }
      fprintf(fp, "%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n", n, time_dense_matvec,
              time_dense_dmatvec, time_nfft_matvec, time_nfft_dmatvec, time_afn_solve,
              time_afn_logdet, time_afn_trace);
      fclose(fp);
      printf("\nResults appended to scaling.csv\n");
   }

   // Cleanup
   Nfft4GPKernelFree(K_dense);
   if (dK_dense) free(dK_dense);
   Nfft4GPKernelParamFree(kparams_dense);
   Nfft4GPAdditiveNFFTKernelFree(kparams_nfft);
   Nfft4GPPrecondAFNFree(afn);
   free(X);
   free(windows);
   free(x_vec);
   free(y_vec);
   free(y_grad);
   free(z_vec);

   return 0;
}
