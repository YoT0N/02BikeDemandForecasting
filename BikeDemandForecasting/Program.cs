using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.Transforms.TimeSeries;
using System.Data.SqlClient;

namespace BikeDemandForecasting;

class Program
{
    static void Main(string[] args)
    {
        Console.OutputEncoding = System.Text.Encoding.UTF8;

        Console.WriteLine("╔══════════════════════════════════════════════════════════════╗");
        Console.WriteLine("║   Прогнозування попиту на оренду велосипедів (ML.NET + SSA)  ║");
        Console.WriteLine("╚══════════════════════════════════════════════════════════════╝");
        Console.WriteLine();

        string rootDir = AppDomain.CurrentDomain.BaseDirectory;


        string dbFilePath = Path.Combine(rootDir, "Data", "DailyDemand.mdf");
        string modelPath  = Path.Combine(rootDir, "MLModel.zip");

        var connectionString =
            $"Data Source=(LocalDB)\\MSSQLLocalDB;" +
            $"AttachDbFilename={dbFilePath};" +
            $"Integrated Security=True;Connect Timeout=30;";

        Console.WriteLine("► Ініціалізація середовища ML.NET...");
        MLContext mlContext = new MLContext();

        Console.WriteLine("► Завантаження даних із бази даних SQL Server...");

        DatabaseLoader loader = mlContext.Data.CreateDatabaseLoader<ModelInput>();

        string query =
            "SELECT RentalDate, " +
            "CAST(Year as REAL) as Year, " +
            "CAST(TotalRentals as REAL) as TotalRentals " +
            "FROM Rentals";

        DatabaseSource dbSource = new DatabaseSource(
            SqlClientFactory.Instance, connectionString, query);

        IDataView dataView = loader.Load(dbSource);

        IDataView firstYearData  = mlContext.Data.FilterRowsByColumn(dataView, "Year", upperBound: 1);
        IDataView secondYearData = mlContext.Data.FilterRowsByColumn(dataView, "Year", lowerBound: 1);

        Console.WriteLine("  ✓ Дані успішно завантажені.");
        Console.WriteLine();

        Console.WriteLine("► Побудова конвеєра часового ряду (SSA — Singular Spectrum Analysis)...");

        var forecastingPipeline = mlContext.Forecasting.ForecastBySsa(
            outputColumnName:             "ForecastedRentals",
            inputColumnName:              "TotalRentals",
            windowSize:                   7,
            seriesLength:                 30,
            trainSize:                    365,
            horizon:                      7,
            confidenceLevel:              0.95f,   // рівень довіри — 95%
            confidenceLowerBoundColumn:   "LowerBoundRentals",
            confidenceUpperBoundColumn:   "UpperBoundRentals");

        Console.WriteLine("► Навчання моделі на даних першого року...");
        SsaForecastingTransformer forecaster = forecastingPipeline.Fit(firstYearData);
        Console.WriteLine("  ✓ Модель успішно навчена.");
        Console.WriteLine();

        Evaluate(secondYearData, forecaster, mlContext);

        Console.WriteLine("► Збереження моделі...");
        var forecastEngine = forecaster.CreateTimeSeriesEngine<ModelInput, ModelOutput>(mlContext);
        forecastEngine.CheckPoint(mlContext, modelPath);
        Console.WriteLine($"  ✓ Модель збережено: {modelPath}");
        Console.WriteLine();

        Forecast(secondYearData, 7, forecastEngine, mlContext);

        Console.WriteLine();
        Console.WriteLine("════════════════════════════════════════════════════════════════");
        Console.WriteLine("  Лабораторну роботу виконано успішно!");
        Console.WriteLine("════════════════════════════════════════════════════════════════");
        Console.WriteLine("\nНатисніть будь-яку клавішу для виходу...");
        Console.ReadKey();
    }


    static void Evaluate(IDataView testData, ITransformer model, MLContext mlContext)
    {
        Console.WriteLine("► Оцінка якості моделі...");

        IDataView predictions = model.Transform(testData);

        IEnumerable<float> actual =
            mlContext.Data.CreateEnumerable<ModelInput>(testData, reuseRowObject: true)
                .Select(obs => obs.TotalRentals);

        IEnumerable<float> forecast =
            mlContext.Data.CreateEnumerable<ModelOutput>(predictions, reuseRowObject: true)
                .Select(pred => pred.ForecastedRentals[0]);

        var metrics = actual.Zip(forecast, (a, f) => a - f);

        double mae  = metrics.Average(e => Math.Abs(e));
        double rmse = Math.Sqrt(metrics.Average(e => Math.Pow(e, 2)));

        Console.WriteLine();
        Console.WriteLine("┌─────────────────────────────────────┐");
        Console.WriteLine("│         МЕТРИКИ ОЦІНКИ МОДЕЛІ        │");
        Console.WriteLine("├─────────────────────────────────────┤");
        Console.WriteLine($"│  Середня абсолютна похибка (MAE):   │");
        Console.WriteLine($"│    {mae,10:F3}                          │");
        Console.WriteLine($"│  Корінь середньокв. похибки (RMSE): │");
        Console.WriteLine($"│    {rmse,10:F3}                          │");
        Console.WriteLine("└─────────────────────────────────────┘");
        Console.WriteLine();
    }


    static void Forecast(
        IDataView testData,
        int horizon,
        TimeSeriesPredictionEngine<ModelInput, ModelOutput> forecaster,
        MLContext mlContext)
    {
        Console.WriteLine("► Формування прогнозу на наступні 7 днів...");
        Console.WriteLine();

        ModelOutput forecastResult = forecaster.Predict();

        IEnumerable<string> forecastOutput =
            mlContext.Data
                .CreateEnumerable<ModelInput>(testData, reuseRowObject: false)
                .Take(horizon)
                .Select((ModelInput rental, int index) =>
                {
                    string date          = rental.RentalDate.ToShortDateString();
                    float  actual        = rental.TotalRentals;
                    float  lower         = Math.Max(0, forecastResult.LowerBoundRentals[index]);
                    float  predicted     = forecastResult.ForecastedRentals[index];
                    float  upper         = forecastResult.UpperBoundRentals[index];
                    float  error         = Math.Abs(actual - predicted);
                    string accuracyMark  = error < 500 ? "✓" : (error < 1000 ? "~" : "✗");

                    return
                        $"  Дата:              {date}\n" +
                        $"  Факт (оренди):     {actual,8:F0}\n" +
                        $"  Нижня межа:        {lower,8:F3}\n" +
                        $"  Прогноз:           {predicted,8:F3}   [{accuracyMark}]\n" +
                        $"  Верхня межа:       {upper,8:F3}\n" +
                        $"  Відхилення:        {error,8:F1} орендів\n";
                });

        Console.WriteLine("┌─────────────────────────────────────────────────────────────┐");
        Console.WriteLine("│                   ПРОГНОЗ ОРЕНДИ ВЕЛОСИПЕДІВ                 │");
        Console.WriteLine("│           (горизонт: 7 днів, рівень довіри: 95%)             │");
        Console.WriteLine("├─────────────────────────────────────────────────────────────┤");

        foreach (var line in forecastOutput)
        {
            Console.WriteLine(line);
            Console.WriteLine("  " + new string('─', 58));
        }

        Console.WriteLine("└─────────────────────────────────────────────────────────────┘");
        Console.WriteLine();
        Console.WriteLine("  Умовні позначення точності прогнозу:");
        Console.WriteLine("  ✓ — відхилення < 500  (висока точність)");
        Console.WriteLine("  ~ — відхилення < 1000 (прийнятна точність)");
        Console.WriteLine("  ✗ — відхилення ≥ 1000 (низька точність)");
    }
}
