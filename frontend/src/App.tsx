import { Link, Outlet } from "@tanstack/react-router";
import { HeartPulse } from "lucide-react";

import { DisclaimerBanner } from "@/components/DisclaimerBanner";

const NAV = [
  { to: "/", label: "Predict" },
  { to: "/batch", label: "Batch" },
  { to: "/compare", label: "Compare" },
];

export function RootLayout() {
  return (
    <div className="min-h-screen">
      <DisclaimerBanner />
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-5xl items-center justify-between px-4 py-3">
          <div className="flex items-center gap-2 font-semibold">
            <HeartPulse className="h-5 w-5 text-red-500" />
            Heart Disease MLOps
          </div>
          <nav className="flex gap-1">
            {NAV.map((item) => (
              <Link
                key={item.to}
                to={item.to}
                className="rounded-md px-3 py-1.5 text-sm text-slate-600 hover:bg-slate-100 [&.active]:bg-slate-900 [&.active]:text-white"
                activeOptions={{ exact: item.to === "/" }}
              >
                {item.label}
              </Link>
            ))}
          </nav>
        </div>
      </header>
      <main className="mx-auto max-w-5xl px-4 py-6">
        <Outlet />
      </main>
    </div>
  );
}
