import matplotlib.pyplot as plt


def plot_isotopic_signal_vs_depth(depth, d18O, d18O_diff) -> None:
    plt.figure(1)
    plt.title("Isotopic signal vs Depth")
    plt.plot(depth, d18O, label="interm. + compaction")
    plt.plot(depth, d18O_diff, label="interm. + compaction + diffusion")
    plt.xlabel("depth(m)")
    plt.ylabel("d18 (per mil)")
    plt.legend()


def plot_time_vs_isotopic_signal(
    time_dt, time_resampled_dt, d18O_diff, d18O_diff_resampled
) -> None:
    plt.figure(2)
    plt.title("Time vs isotopic signal")
    plt.plot(time_dt, d18O_diff, label="interm. + compaction + diffusion")
    plt.plot(
        time_resampled_dt,
        d18O_diff_resampled,
        label="interm. + compaction + diffusion + resampling",
    )
    plt.xlabel("depth(m)")
    plt.ylabel("d18 (per mil)")
    plt.legend()

    plt.show()
