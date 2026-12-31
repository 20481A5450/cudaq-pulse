// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

export default {
  // The gallery is development only, so its class names must not add CSS to the app.
  content: ["./index.html", "./src/**/*.{ts,tsx}", "!./src/gallery/**"],
  theme: {
    extend: {},
  },
  plugins: [],
};
