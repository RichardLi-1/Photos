// AGP 9 compiles Kotlin itself ("built-in Kotlin": no kotlin-android plugin, no kotlinOptions). It depends on KGP 2.2.10
// at runtime; this classpath entry raises that to the Kotlin release we use, as the AGP 9 release notes describe.
buildscript {
    repositories {
        google()
        mavenCentral()
    }
    dependencies {
        classpath("org.jetbrains.kotlin:kotlin-gradle-plugin:2.4.21")
    }
}

plugins {
    id("com.android.application") version "9.5.1" apply false
    id("org.jetbrains.kotlin.plugin.compose") version "2.4.21" apply false
}
