/*
 * Copyright (C) 2026 Honu Robotics
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 *
 * The waves have the statistics their spectrum specifies:
 *
 *   1. The variance of the height, averaged over a few seeds, is the
 *      integral of the Pierson-Moskowitz spectrum. It was four times that.
 *   2. Waves mirrored about the wind draw independently. A third of them had
 *      opposite draws.
 *   3. The JONSWAP peak sharpening is random over consecutive seeds. It went
 *      up and down with them.
 *   4. The depth factor of the TMA spectrum is that of linear wave theory.
 *
 * The seeds are fixed, so a result only changes with the code or the
 * standard library, and the tolerances leave room for the latter. This is
 * not a full verification of the wave field: gz-maritime has one, to run by
 * hand, in gz_waves_provider_fft/verification.
 */

#include "ehukai/All.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <iostream>
#include <string>
#include <vector>

int main()
{
  using namespace ehukai;

  std::cout << "Spectrum tests\n\n";

  bool ok = true;
  auto demand = [&](bool cond, const std::string &msg) {
    std::cout << "  " << (cond ? "[ok]   " : "[FAIL] ") << msg << "\n";
    if (!cond) ok = false;
  };

  Parameters<float> params;
  params.resolutionPowerOfTwo = 6;   // 64x64 keeps this fast
  params.windSpeed = 10.0f;
  params.spectrum.type = kPiersonMoskowitzSpectrum;
  const double g = params.gravity;
  const double wind = params.windSpeed;
  // Six wavelengths of the peak, which is at 0.879 g / wind.
  params.domain =
      static_cast<float>(6.0 * TAU<double> * wind * wind / (0.879 * 0.879 * g));

  // --- 1 and 2. Height and independence of the waves -----------------------
  {
    constexpr int kSeeds = 16;
    const int n = params.resolution();
    const std::size_t width = static_cast<std::size_t>(n) / 2 + 1;
    Propagationf propagation(params);
    PropagatedStatef state(params);
    double variance = 0.0;
    int pairs = 0, tied = 0;
    for (int seed = 1; seed <= kSeeds; ++seed)
    {
      params.random.seed = seed;
      const InitialStatef initial(params);
      propagation.propagate(params, initial, state, 50.0f, false);
      for (int y = 0; y < n; ++y)
        for (int x = 0; x < n; ++x)
          variance += std::pow(static_cast<double>(state.Height(x, y)), 2);

      // Row y holds ky and row n - y holds -ky.
      const std::complex<float> *h = initial.HSpectralPos.cdata();
      for (int y = 1; y < n / 2; ++y)
      {
        for (std::size_t x = 1; x + 1 < width; ++x)
        {
          const auto a = h[static_cast<std::size_t>(y) * width + x];
          const auto b = h[static_cast<std::size_t>(n - y) * width + x];
          if (std::abs(a) <= 0.0f) continue;
          ++pairs;
          if (std::abs(a + std::conj(b)) < 0.02f * std::abs(a)) ++tied;
        }
      }
    }
    variance /= 1.0 * kSeeds * n * n;

    // Integral of 8.1e-3 g^2 / w^5 exp(-0.74 (g / (wind w))^4).
    const double specified = 8.1e-3 * std::pow(wind, 4) / (4 * 0.74 * g * g);
    const double ratio = variance / specified;
    std::cout << "  height variance / specified: " << ratio << "\n";
    demand(std::abs(ratio - 1.0) < 0.15,
           "Pierson-Moskowitz: the height has the variance of the spectrum");

    std::cout << "  mirrored waves with opposite draws: " << tied << " of "
              << pairs << "\n";
    demand(pairs > 0 && tied < pairs / 100,
           "InitialState: waves mirrored about the wind are independent");
  }

  // --- 3. JONSWAP peak sharpening ------------------------------------------
  {
    constexpr int kSeeds = 200;
    const float peak = modalAngularFrequencyJONSWAP<float>(
        params.gravity, params.windSpeed, params.fetch);
    std::vector<double> gamma;
    double mean = 0.0;
    for (int seed = 1; seed <= kSeeds; ++seed)
    {
      params.random.seed = seed;
      gamma.push_back(JONSWAPSpectrum<float>(params).peakSharpening(peak));
      mean += gamma.back() / kSeeds;
    }
    double square = 0.0, neighbors = 0.0;
    for (std::size_t i = 0; i < gamma.size(); ++i)
    {
      square += (gamma[i] - mean) * (gamma[i] - mean);
      if (i > 0) neighbors += (gamma[i] - mean) * (gamma[i - 1] - mean);
    }
    const double correlation = neighbors / square;
    std::cout << "  peak sharpening: mean " << mean
              << ", correlation of consecutive seeds " << correlation << "\n";
    demand(std::abs(mean - 3.3) < 0.3, "JONSWAP: mean peak sharpening");
    demand(std::abs(correlation) < 0.3,
           "JONSWAP: consecutive seeds give independent peak sharpening");
  }

  // --- 4. TMA depth factor -------------------------------------------------
  {
    const TMASpectrum<double> tma{Parameters<double>()};
    const Parameters<double> defaults;
    double worst = 0.0;
    for (double kh = 0.05; kh < 15.0; kh *= 1.1)
    {
      const double omega =
          std::sqrt(defaults.gravity * kh / defaults.depth * std::tanh(kh));
      const double expected = std::pow(std::tanh(kh), 2) /
                              (1.0 + 2.0 * kh / std::sinh(2.0 * kh));
      worst = std::max(
          worst, std::abs(tma.kitaigorodskiiDepth(omega) / expected - 1.0));
    }
    std::cout << "  depth factor, largest relative error: " << worst << "\n";
    demand(worst < 1e-6, "TMA: the depth factor is that of linear theory");
  }

  std::cout << "\nresult: " << (ok ? "PASS" : "FAIL") << "\n";
  return ok ? 0 : 1;
}
