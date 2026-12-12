import { describe, expect, it } from "vitest";
import { render, screen } from "@testing-library/react";
import { HostBudgets } from "@/components/HostBudgets";
import type { RamOffloadPlan } from "@/types";

const plan = (over: Partial<RamOffloadPlan> = {}): RamOffloadPlan => ({
  supported: true,
  mode: "cpu_offload_gb",
  needed: true,
  offload_gib: 40,
  recommended_gpu_layers: null,
  recommended_flag: "--cpu-offload-gb 40",
  host_ram_gib: 167,
  fits_with_offload: true,
  reason: "",
  ...over,
});

describe("HostBudgets", () => {
  it("shows planned RAM offload against the 75% limit and live disk room", () => {
    render(
      <HostBudgets
        ramOffload={plan()}
        offloadEnabled
        liveVm={{ ram_used_gib: 21, ram_total_gib: 167, disk_used_gib: 80, disk_total_gib: 235 }}
        modelFilesGib={56}
        ggufEngine={false}
      />
    );
    expect(screen.getByText("Offload: 40 GiB")).toBeInTheDocument();
    expect(screen.getByText("125.3 GiB")).toBeInTheDocument(); // 75% of 167
    expect(screen.getByText("21 GiB")).toBeInTheDocument(); // in use now
    expect(screen.getByText("Free: 155 GiB")).toBeInTheDocument();
    expect(screen.queryByText(/exceed free space/)).not.toBeInTheDocument();
  });

  it("ignores the plan when offload is off and flags a model larger than free disk", () => {
    render(
      <HostBudgets
        ramOffload={plan()}
        offloadEnabled={false}
        liveVm={{ ram_used_gib: 10, ram_total_gib: 50, disk_used_gib: 90, disk_total_gib: 100 }}
        modelFilesGib={56}
        ggufEngine
      />
    );
    expect(screen.getByText("No offload")).toBeInTheDocument();
    expect(screen.getByText(/exceed free space unless they are already downloaded/)).toBeInTheDocument();
    expect(screen.getByText(/GGUF files are memory-mapped/)).toBeInTheDocument();
  });

  it("falls back to the estimated host RAM and waits for a VM to size the disk", () => {
    render(<HostBudgets ramOffload={plan({ needed: false, offload_gib: 0 })} offloadEnabled liveVm={null} modelFilesGib={56} ggufEngine={false} />);
    expect(screen.getByText("Host RAM (167 GiB est.)")).toBeInTheDocument();
    expect(screen.getByText("Size known once a VM runs")).toBeInTheDocument();
  });
});
