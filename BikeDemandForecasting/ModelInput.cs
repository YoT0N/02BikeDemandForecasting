using Microsoft.ML.Data;

namespace BikeDemandForecasting;

public class ModelInput
{
    public DateTime RentalDate { get; set; }

    public float Year { get; set; }

    public float TotalRentals { get; set; }
}
