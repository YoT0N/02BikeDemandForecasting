namespace BikeDemandForecasting;

public class ModelOutput
{
    public float[] ForecastedRentals { get; set; } = Array.Empty<float>();

    public float[] LowerBoundRentals { get; set; } = Array.Empty<float>();

    public float[] UpperBoundRentals { get; set; } = Array.Empty<float>();
}
