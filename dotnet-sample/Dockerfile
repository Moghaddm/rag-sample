# Use the .NET 9.0 runtime as the base image
FROM mcr.microsoft.com/dotnet/aspnet:9.0 AS base
WORKDIR /app
EXPOSE 80
EXPOSE 443

# Use the .NET 9.0 SDK for building the application
FROM mcr.microsoft.com/dotnet/sdk:9.0 AS build
WORKDIR /app

# Copy the .csproj and restore dependencies
COPY . .
RUN dotnet restore

# Copy everything else and build the application
COPY . .
RUN dotnet build -c Release -o /app/build

# Publish the application as a release build
FROM build AS publish
RUN dotnet publish -c Release -o /app/publish

# Use the base image and deploy the app
FROM base AS final
WORKDIR /app
COPY --from=publish /app/publish .
ENTRYPOINT ["dotnet", "rag.dll"]